"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python -m serve.server --engine maya --config maya.json --port 8080   (the real engine, resident)

Endpoints: POST /v1/chat/completions and /v1/responses (OpenAI, stream and non-stream), POST /v1/messages (Anthropic, stream and
non-stream), POST /tokenize and /detokenize, GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time behind a FIFO (plan: one resident sequence).
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"strata_mcp": true` - the web app does; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `maya-vision` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP, TIFF, AVIF, ... (agents like omp send WebP) are
converted to PNG first with Pillow.  DeepSeek-V4.1 (maya-ds4, `INFO vision=ds4`) runs its vision tower in the engine:
the server only resizes the pictures (serve/ds4_vision.py) and sends their pixels with `GENI`; so does
MiniMax-M3.1-Flash (maya-mm3 with --vision on, `INFO vision=mm3`, serve/mm3_vision.py) and Hy4-flash (maya-hy4 with a
pack that has the mmproj file, `INFO vision=hy4`, serve/hy4_vision.py).
Requests whose prompt plus max tokens exceed the engine's context are REJECTED with 400, never truncated.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `strata --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations

import argparse
import atexit
import collections
import contextlib
import dataclasses
import base64
import bisect
import hashlib
import hmac
import codecs
import itertools
import json
import math
import os
import queue
import socket
import re
import shutil
import subprocess
import struct
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import uuid
import socketserver
# systemd socket activation (maya.socket): maya.py hands the listening socket over as a file
# descriptor (MAYA_LISTEN_FD). Take ownership right away - our own dup, wrapped and held in a
# module global - before any import or startup step can lose the raw fd number (a close of it
# mid-startup makes later opens cycle through that number). server_bind() then serves on this
# object's socket; the original fd is left open as a harmless duplicate.
_LISTEN_SOCK = None
_lfd_raw = os.environ.get("MAYA_LISTEN_FD")
if _lfd_raw:
    try:
        # our own dup, wrapped and held: Python owns the fd from here on (see server_bind)
        _LISTEN_SOCK = socket.socket(fileno=os.dup(int(_lfd_raw)))
    except OSError:
        _LISTEN_SOCK = None
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.bat) as well as a module
from serve import ds4_vision, gpu_map, hy4_vision, ling_vision, loop_guard, mm3_vision, model_api, model_pull, models, savings  # noqa: E402
from serve import attach, mixed_gpus, runtime_process  # noqa: E402
from serve import glm_link  # noqa: E402  GLM on an AMD APU + an NVIDIA card ("mixed_gpus")
from serve import qwen4moe_vision  # noqa: E402  Qwen4: its own Qwen3-VL tower runs in maya-qwen4moe
from serve import nemochonk_vision  # noqa: E402  NemoChonk: its Pixtral tower runs in maya-nemochonk

ENGINE_VISION = (ds4_vision.Vision, mm3_vision.Vision, qwen4moe_vision.Vision, nemochonk_vision.Vision)  # the engines that run their vision
#                                                          tower themselves (hy4_vision.Vision is an mm3_vision.Vision)
HY4_TEXT_ONLY = "Hy4-Flash with its pictures off"         # (no vision tower loaded: the errors' name for it)
HY4_LANE_FILE = ROOT / "data" / "hy4-cpu-lane.txt"        # (maya-hy4's 4-bit copies' verdict on this PC: child_env)
HY4_ROUTE_FILE = ROOT / "data" / "hy4-prompt-route.txt"   # (... its prompt route's rates measured on this PC: child_env)
GLM_CPU_CAL_FILE = ROOT / "data" / "glm-cpu-cal.txt"      # (the GLM engine's CPU lane timing, kept from its first start)
HY4_DRAFT_FILE = ROOT / "data" / "hy4-drafting.txt"       # (... and its drafting, --drafting auto: child_env)
HY4_MEASURE_DOCS = ("docs/SETTINGS.md", "README.md")      # (... the text its first start measures them on: hy4_measure_ids)
HY4_MEASURE_CHARS = 200_000                               # (... about 55K tokens of it: up to 12 prompt chunks of 4096)


def hy4_hot_file(cfg: dict) -> Path:
    """maya-hy4's HY4_HOT scores for this config's model (each layer's experts a start places in VRAM): in the data
    folder, a file a model - named by its folder (the pack's maya-hy4 folder sits in it)."""
    args = cfg.get("args") or []
    pack = Path(args[args.index("--pack") + 1]) if "--pack" in args[:-1] else None
    name = "" if pack is None else pack.parent.name if pack.name == "maya-hy4" else pack.name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "model"
    return ROOT / "data" / f"hy4-expert-hot-{name}.bin"


HY4_HOT_SEEDS = ROOT / "data" / "hy4-hot-seed"            # (the scores Maya ships, a file a size: hy4_hot_seed)
#                                                          (Maya-S and -L: Maya-XS's copied, until learned on their own packs)


def hy4_hot_seed(cfg: dict) -> Path | None:
    """The HY4_HOT scores Maya ships for this config's model - data/hy4-hot-seed/hy4-expert-hot-<folder>.bin, the
    folder's name as hy4_hot_file has it (a layout's folder, Hy4-Flash-Maya-XS-8GB, takes its size's) - for a PC that
    has no file of its own yet: its first start then places the experts as every start after it.  None: no such set."""
    name = hy4_hot_file(cfg).name
    stem = name[len("hy4-expert-hot-"):-len(".bin")]
    size = re.match(r"(Hy4(?:\.1)?-Flash-Maya-[A-Za-z0-9]+)-", stem)
    for s in dict.fromkeys([stem] + ([size.group(1)] if size else [])):
        p = HY4_HOT_SEEDS / f"hy4-expert-hot-{s}.bin"
        if p.is_file():
            return p
    return None


def hy4_measure_ids(cfg: dict) -> Path | None:
    """The text maya-hy4 measures this PC's choices on at its first start here (HY4_MEASURE_IDS): whether the CPU
    lane's 4-bit expert copies pay and the prompt route's rates, before it says READY - so the first answers read
    their prompts as fast as at the starts after.  This install's docs in the model's tokens, written once into the
    data folder (a file a tokenizer).  None: no tokenizer, or the file cannot be written - the engine then measures
    while it answers, as before."""
    tdir = Path(cfg.get("tokenizer") or "")
    vocab = tdir / "vocab.json"
    if not cfg.get("tokenizer") or not vocab.is_file():
        return None
    try:
        tag = hashlib.md5(vocab.read_bytes()).hexdigest()[:10]
    except OSError:
        return None
    path = ROOT / "data" / f"hy4-measure-ids-{tag}.txt"
    if path.is_file():
        return path
    try:
        import strata_tokenizer as ST
        text = ""
        for name in HY4_MEASURE_DOCS:
            p = ROOT / name
            if p.is_file() and len(text) < HY4_MEASURE_CHARS:
                text += p.read_text(encoding="utf-8", errors="replace")[:HY4_MEASURE_CHARS - len(text)] + "\n\n"
        ids = ST.Tokenizer.from_dir(tdir).encode(text)
        if len(ids) < 8192:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(f"# maya: {', '.join(HY4_MEASURE_DOCS)} in the model's tokens ({len(ids)}) - the text maya-hy4 "
                       "measures a PC's 4-bit copies and prompt route on at its first start there\n" +
                       ",".join(map(str, ids)) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path
    except Exception:  # noqa: BLE001 - no text: the engine measures while it answers, as before
        return None


# (... and what stands for a picture in a tool result then: the agent's turn goes on)
HY4_PICTURE_NOTE = "[a picture was here; pictures are off on this server, so it was not read]"


def hy4_tool_pictures_noted(messages: list) -> list:
    """Hy4-Flash with no vision tower loaded: the pictures (and videos) in tool results - an agent read an image file,
    a tool took a screenshot - as a short text note, so the agent's turn goes on instead of failing at every retry.
    A user's picture is left: the 400 that says why."""
    out = []
    for m in messages:
        c = m.get("content")
        if m.get("role") == "tool" and isinstance(c, list) and \
                any(isinstance(i, dict) and i.get("type") in ("image", "video") for i in c):
            m = {**m, "content": [{"type": "text", "text": HY4_PICTURE_NOTE}
                                  if isinstance(i, dict) and i.get("type") in ("image", "video") else i for i in c]}
        out.append(m)
    return out
from serve.frontend import (CALL_END, CALL_START, DSML, MINIMAX_NS, THINK_AGAIN, ChatTemplate, Event, OutputParser,  # noqa: E402
                            EFFORT_WORDS, QWEN_EFFORT, anthropic_to_messages, check_messages, config_effort,
                            deepseek_effort_kwargs,
                            deepseek_images,
                            effort_kwargs,
                            effort_level, effort_name, literal_tags, mark_literals, media_of, openai_to_messages,
                            plain_spans_for_prompt, unmark_literals, LiteralMemo, TemplateError)
from serve.mcp import McpCancelled, hub_from_config  # noqa: E402
from serve.responses import (ResponseStore, input_items, input_page, normalize_request,  # noqa: E402
                             new_response, response_collect, response_events)
from serve.response_config import ENV_KEYS as RESPONSE_ENV_KEYS, limits_from_env  # noqa: E402
from serve.response_jobs import BackgroundJobs, JobError  # noqa: E402
from serve.response_store import StoreBusy  # noqa: E402
from serve.update import RESTART_EXIT, Updater  # noqa: E402
from serve import glm_dsa_product, glm_dsa_tune  # noqa: E402  (GLM-5.3, glm-dsa: the pack test, its release gate, its knobs)
from serve import qwen4moe_chat  # noqa: E402  (Qwen4: its end set, its engine's thinking close, its restore points)
from serve.glm_dsa_template import reads_images  # noqa: E402
import maya_names  # noqa: E402  (tools/) the settings' names users see (MAYA_*) and the older ones the code reads
import maya_quants  # noqa: E402  (tools/) the quants' names users see (the model first: "GLM-5.3-Flash · Maya-S")

try:                        # Project Maya's release (the dashboard's About; the engine's INFO carries none)
    MAYA_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip() or None
except OSError:
    MAYA_VERSION = None
MAC_FREE_SETTLE_BYTES = 1 << 30    # macOS: the old engine's memory is back once free memory rises by less than this ...
MAC_FREE_POLL_S = 0.5              # ... between two reads this far apart


def mac_free_bytes() -> int | None:
    """What macOS could give a process now (vm_stat: free, inactive, purgeable and speculative pages), as maya-metal's
    free_memory() counts it; None when vm_stat can't say."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    size = re.search(r"page size of (\d+) bytes", out)
    counts = [re.search(rf"^Pages {k}:\s+(\d+)", out, re.M) for k in ("free", "inactive", "purgeable", "speculative")]
    if not size or not all(counts):
        return None
    return sum(int(c.group(1)) for c in counts) * int(size.group(1))


def pid_gone(pid: int) -> bool:
    """Whether a process has ended (gone, or a zombie that only waits to be reaped: its memory is already freed)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:                                    # (EPERM: someone else's process by that number - alive)
        return False
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except (OSError, IndexError):
        return False


def linux_avail_bytes() -> int | None:
    """MemAvailable of /proc/meminfo in bytes (Linux; an APU's GPU memory is this RAM), or None."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def wait_gpu_release(pid: int, timeout: float = 60.0):
    """An engine that has ended still holds its GPU memory for a few seconds - the driver frees tens of GB of VRAM and
    its pinned RAM tier after the process is gone - and an engine started at once finds the cards full (the split
    search measures them before anything loads: the context reload's new engine got 0.09 GB and failed).  Waits until
    no GPU lists the process any more (NVML), or a few seconds where NVML can't say (AMD).  On a Mac no GPU lists it,
    but its unified memory comes back over seconds too, and maya-metal sizes its expert pool from what is free when it
    starts (a restart after a crash came back with a smaller pool, partly streaming from the SSD and MTP off): waits
    until free memory stops rising."""
    if sys.platform == "darwin":
        t0, prev = time.time(), mac_free_bytes()
        while prev is not None and time.time() - t0 < timeout:
            time.sleep(MAC_FREE_POLL_S)
            cur = mac_free_bytes()
            if cur is None or cur - prev < MAC_FREE_SETTLE_BYTES:
                break
            prev = cur
        return
    try:
        from serve.telemetry import gpu_pids
    except ImportError:
        gpu_pids = None
    t0 = time.time()
    while time.time() - t0 < timeout:
        pids = gpu_pids() if gpu_pids else None
        if pids is None:
            # (AMD, no NVML: no GPU list to ask.  The old engine's process gone first, then on Linux - where a
            #  unified-memory APU's memory is the PC's RAM - until MemAvailable stops rising: a new engine started
            #  while 100+ GB were still held planned its experts into memory that was not there (Sun, 15 Dec 2026).
            #  At least the 5 s of before)
            while time.time() - t0 < timeout and not pid_gone(pid):
                time.sleep(0.5)
            if sys.platform.startswith("linux"):
                prev = linux_avail_bytes()
                while prev is not None and time.time() - t0 < timeout:
                    time.sleep(MAC_FREE_POLL_S)
                    cur = linux_avail_bytes()
                    if cur is None or cur - prev < MAC_FREE_SETTLE_BYTES:
                        break
                    prev = cur
            time.sleep(max(0.0, 5.0 - (time.time() - t0)))
            took = time.time() - t0
            if took >= timeout:
                print(f"[maya] the old engine's memory was not all back after {timeout:.0f} s; starting anyway", flush=True)
            elif took > 6:
                print(f"[maya] the old engine has ended and its memory is back ({took:.0f} s)", flush=True)
            return
        if pid not in pids:
            if time.time() - t0 > 1:
                print(f"[maya] the GPUs freed the engine's memory in {time.time() - t0:.0f} s", flush=True)
            return
        time.sleep(0.5)
    print(f"[maya] the GPUs still list the old engine after {timeout:.0f} s; starting anyway", flush=True)


def nvml_pids(pid: int | None, listed: set) -> set:
    """The pids NVML may list a process the server started under (the GPU map): its own - or, when NVML lists
    processes but not that one, also those of every process it started in turn: an engine run through a launcher (a
    script that does not exec it, `nsys launch`, a debugger) holds its GPU memory in a child of the process the server
    started.  psutil finds them (setup installs it); without it, the pid alone."""
    if pid is None:
        return set()
    if pid in listed or not listed:
        return {pid}
    try:
        import psutil
        return {pid} | {c.pid for c in psutil.Process(pid).children(recursive=True)}
    except Exception:  # noqa: BLE001 - no psutil, or the process has just ended: the pid alone
        return {pid}


# the dashboard's Context size range (serve/models.py: the Models page's Engine settings offer the same one)
CONTEXT_MIN, CONTEXT_FALLBACK_MAX = models.CONTEXT_MIN, models.CONTEXT_FALLBACK_MAX
CONTEXT_TESTED, CONTEXT_TESTED_DEFAULT = models.CONTEXT_TESTED, models.CONTEXT_TESTED_DEFAULT
# the engine log's lines a report carries (maya.py's --report reads the same ones)
REPORT_LINES = re.compile(r"glm fast:|glm prefill: (?:CUDA|HIP)|glm split|glm stat|glm slots|glm vram|ds4 serve: prompt read|glm prefill: \d|^maya-ling:|^ling (?:prompt|stat|split|vram|cal|numa|profile|env|draft)|ERR|error|"
                          r"failed|out of memory|WARNING|^maya-qwen4moe:|^qwen4moe serve: ", re.I)
IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
CTX_SLACK = 8               # `strata --serve` rejects prompt + max_new + 8 > context: keep the same margin here
TEXT_FILE_MIN, TEXT_FILE_MAX = 512 * 1024, 16 * 1024 * 1024


def text_file_limit(context: int) -> int:
    """The largest text file the chat page attaches (#635): the context holds at most this many bytes of text (about 4
    bytes a token), at least the 512 KB the page always took and at most 16 MB.  The page sends the file as text, so
    the real limit is the model's context; the page says so when a file is over it."""
    return max(TEXT_FILE_MIN, min(TEXT_FILE_MAX, int(context or 0) * 4))
# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.  5 s: drafted
# tokens come in bursts of 1-4 a step, and over 2 s the rate swung +-25% around the engine's steady one
RATE_WINDOW_S = 5.0
RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here
# A request that waited this long in the FIFO gets a line in the server window when its turn comes: with nothing else
# logged, a queue that had stopped moving (and requests piling up behind it) was indistinguishable from a busy server.
QUEUE_LOG_S = 5.0
# A queued request's keep-alive while it waits for its first turn (#483): often enough for any stream-idle timeout,
# seldom enough to cost nothing (queue_ping_seconds: MAYA_QUEUE_PING_S sets another).
QUEUE_PING_S = 2.0
# The queue watchdog (Service.start_queue_watch): how often it looks, the age at which the first waiter means the
# queue has stopped moving, and how often it says so again while it stays that way.
QUEUE_TICK_S = 15.0
QUEUE_WEDGED_S = 120.0
QUEUE_WARN_S = 60.0


# ------------------------------------------------------------------------------------------------ engines
class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event) -> Iterator[int]: ...


PEAK_MIN_TOKENS = 32   # the Monitor's peak decode speed: answers this long or longer (a few tokens' speed says little)


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 tok_s: float | None = None):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        # tok_s: it writes at about that speed and reports its clock as the engine's DONE does (the Monitor's speeds;
        # `--engine mock` takes MAYA_MOCK_TOK_S)
        self.tok_s = tok_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns, self._runs = self.scripts[0], 0, 0
        self.last_prompt: list[int] = []
        # it samples nothing, so every request's bias is as good as applied; and a scripted token is certain: logprob 0,
        # the only token its row has (logprobs)
        self.info = {"logit_bias": 1, "logprobs": TOP_LOGPROBS_MAX}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        n_top = logprobs_asked(sampling)
        t0, steps = time.time(), self.script[:max_new]
        self._runs += 1
        for i, t in enumerate(steps):
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            if self.tok_s:
                time.sleep((0.8 + 0.4 * ((t * 7919 + self._runs * 104729) % 101) / 100) / self.tok_s)   # (uneven)
                if i == len(steps) - 1:                 # (its DONE, before the last token: the server stops there)
                    self.last = {"generated": i + 1, "decode_ms": (time.time() - t0) * 1000,
                                 "prompt_ms": len(ids) * 0.5, "reused": 0}
            if n_top is not None:
                t = LpToken(t)
                t.lp = (0.0, [(int(t), 0.0)] if n_top > 0 else [])
            yield t


class FairLock:
    """The service's FIFO: waiters get the engine in the order they asked (threading.Lock promises no order), and the
    holder can see that someone is waiting (`waiting()`, the fair slices).  acquire/release/with as threading.Lock.

    With an engine that runs several conversations at once (READY ... multi=<n>) it has n places: a request takes
    one (`units=1`), and what needs the engine to itself - an image encode, a context reload, an update - takes them
    all (the default, and `with`).  Places go in arrival order: a waiter for all of them holds back the ones behind
    it, so it is not starved."""

    def __init__(self, capacity: int = 1):
        self._cv = threading.Condition(threading.Lock())
        self._queue: collections.deque = collections.deque()   # [token, units]
        self.capacity = max(1, int(capacity))
        self._used = 0
        self._yields = 0                                       # runners that decided to give their place up (claim_yield)

    def set_capacity(self, n: int):
        with self._cv:
            n = max(1, int(n))
            if n != self.capacity:
                print(f"[maya] the engine's places: {self.capacity} -> {n} ({self._used} in use)", flush=True)
            self.capacity = n
            # A place held for "all of them" was sized by the old capacity: a smaller engine cannot hold more than it
            # has, or the FIFO would stay jammed (waiting for a place that is never free) - the releases that follow
            # give their places back and are clamped in release().
            self._used = min(self._used, self.capacity)
            self._cv.notify_all()

    def _units(self, units):
        return self.capacity if units is None else max(1, min(int(units), self.capacity))

    def acquire(self, blocking: bool = True, timeout: float = -1, units: int | None = None) -> bool:
        k = self._units(units)
        with self._cv:
            if not self._queue and self._used + k <= self.capacity:
                self._used += k
                return True
            if not blocking:
                return False
        me = self.enqueue(units)
        if self.wait_turn(me, timeout):
            return True
        self.leave(me)
        return False

    def enqueue(self, units: int | None = None) -> object:
        """A place in line (wait_turn waits for it, leave gives it up): a waiter that wakes up now and then (to send
        a heartbeat) keeps its place."""
        me = [object(), self._units(units), time.monotonic(), False]    # (token, units, asked at: the queue watchdog's age, queued again by a fair slice)
        with self._cv:
            self._queue.append(me)
        return me

    def claim_yield(self, slice_s: float) -> bool:
        """The fair slices' decision, made one runner at a time: True when this runner should give its place up now,
        and then counted until it does (yield_place) or says it did not (unclaim_yield).  Without the count, every
        runner past its slice saw the same waiter and gave up its place for it: with 4 conversations running, one
        short request cut all 4, each to read all it had written again.  The waiters that count are the ones that
        asked for a place (a request that has not run yet), and those a slice put back in line once they have waited
        a slice themselves (long answers still take turns); what they need, less the places free and the runners
        already on their way out, is how many more runners give up a place."""
        now = time.monotonic()
        with self._cv:
            need = sum(min(e[1], self.capacity) for e in self._queue
                       if not (len(e) > 3 and e[3]) or now - e[2] >= slice_s)
            if need - (self.capacity - self._used) - self._yields > 0:
                self._yields += 1
                return True
            return False

    def unclaim_yield(self):
        with self._cv:
            self._yields = max(0, self._yields - 1)

    def yield_place(self, units: int | None = 1) -> object:
        """A runner's place given up, and a place in line behind whoever waits now, in one step (the claim ends with it:
        the free place is counted from here)."""
        k = self._units(units)
        me = [object(), k, time.monotonic(), True]
        with self._cv:
            self._queue.append(me)
            self._used -= min(k, self._used)
            self._yields = max(0, self._yields - 1)
            self._cv.notify_all()
        return me

    def wait_turn(self, me, timeout: float = -1) -> bool:
        """Wait until `me` is first in line and its places are free, then hold them (True); False after `timeout`,
        still in line - and False at once when `me` was given up (leave) or is no longer in the line: a wedged FIFO
        (waiting for a place that never comes free) is what a queue that stops moving was."""
        with self._cv:
            end = None if timeout is None or timeout < 0 else time.monotonic() + timeout
            while True:
                if me not in self._queue:
                    return False
                if self._queue[0] is me and self._used + min(me[1], self.capacity) <= self.capacity:
                    self._queue.remove(me)
                    me[1] = min(me[1], self.capacity)
                    self._used += me[1]
                    self._cv.notify_all()                   # the next in line may fit in what is left
                    return True
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._cv.wait(left)

    def leave(self, me):
        with self._cv:
            if me in self._queue:
                self._queue.remove(me)
                self._cv.notify_all()                   # the next one may now be first in line

    def release(self, units: int | None = None):
        k = self._units(units)
        with self._cv:
            if self._used < k:
                # A capacity that shrank under a "all places" holder (the engine restarted with fewer conversations)
                # gives back what it has: raising here would leave the place held for ever - and the next release
                # would too, with every request behind it waiting for a place that never comes.
                print(f"[maya] a place was given back that is not held ({k} of {self._used} in use, capacity "
                      f"{self.capacity}): the engine's conversations changed while it ran", flush=True)
                k = self._used
            self._used -= k
            self._cv.notify_all()

    def locked(self) -> bool:
        return self._used > 0

    def waiting(self) -> int:
        return len(self._queue)

    def oldest_wait(self) -> float:
        """Seconds the request first in line has been waiting (0 when nobody waits): 0 while it is being served."""
        with self._cv:
            if not self._queue:
                return 0.0
            asked = self._queue[0][2] if len(self._queue[0]) > 2 else None
            return time.monotonic() - asked if isinstance(asked, float) else 0.0

    def held_by(self) -> str:
        """What has the engine (for a line when the queue stops moving): the places in use of its capacity."""
        with self._cv:
            return f"{self._used} of {self.capacity} place(s) in use"

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def queue_ping_seconds() -> float:
    """MAYA_QUEUE_PING_S: how often a request waiting for its first turn sends a keep-alive (QUEUE_PING_S)."""
    try:
        return max(0.01, float(os.environ.get("MAYA_QUEUE_PING_S", "") or QUEUE_PING_S))
    except ValueError:
        return QUEUE_PING_S


def fair_slice_seconds() -> float:
    """MAYA_FAIR_SLICE_S: a request that has been answering this long while others wait gives the engine to the next
    one and queues again behind them (0, the default: it keeps the engine to the end, as before)."""
    try:
        return max(0.0, float(os.environ.get("MAYA_FAIR_SLICE_S", "0") or 0))
    except ValueError:
        return 0.0


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""


class EngineFault(EngineDied):
    """The engine ended an answer itself because of an error - a GPU's fault, a failed decode step, numbers gone
    non-finite - with nothing asking it to stop (#827: the server called that "length", as if max_tokens had been
    reached).  Every API reports it as its error (docs/SETTINGS.md, "When the engine stops an answer"), never as a
    finish reason.  restarts: the engine ends after it (its END line), so the next request starts a fresh one.
    partial_text / partial_reasoning: what the answer had written before it (with_partial), which a request that is
    not streamed gets back in its error (HTTP 422, ENGINE_ERROR_STATUS)."""
    engine_fault = True                                  # (serve/responses.py tells it from other failures by this)

    def __init__(self, message: str, restarts: bool = False):
        super().__init__(message)
        self.restarts = restarts
        self.partial_text, self.partial_reasoning = "", ""


# A request that is not streamed and whose answer the engine stopped on an error (EngineFault): 422 with type
# "engine_error" and the text written so far - not a 5xx, 408, 409 or 429, which the OpenAI and Anthropic SDKs send
# again by themselves (the same long request, minutes of decode, for an error the client should see)
ENGINE_ERROR_STATUS = 422

# maya-ds4's END line (ahead of the request's DONE) carries the decode's own reason since #827 - the failed call, the
# position: "END a GPU's state is unknown after this request (<reason>) - the engine ends (exit 3); ..."
END_REASON = re.compile(r"after this request \((.*)\) - the engine ends")


def with_partial(items, text_of):
    """The items as they come; an EngineFault raised among them takes the text they carried (text_of(item) ->
    (answer text, reasoning text)) as its partial_text / partial_reasoning."""
    text, reasoning = [], []
    try:
        for it in items:
            if it is not None:
                t, r = text_of(it)
                text.append(t or "")
                reasoning.append(r or "")
            yield it
    except EngineFault as e:
        e.partial_text, e.partial_reasoning = "".join(text), "".join(reasoning)
        raise
    finally:
        close = getattr(items, "close", None)
        if close is not None:
            close()


def openai_texts(c) -> tuple:
    """A chat completion chunk's (content, reasoning_content) - with_partial's text_of."""
    d = ((c.get("choices") or [{}])[0].get("delta") or {}) if isinstance(c, dict) else {}
    return d.get("content"), d.get("reasoning_content")


def anthropic_texts(item) -> tuple:
    """An Anthropic stream event's (text, thinking) - with_partial's text_of."""
    name, e = item
    d = (e.get("delta") or {}) if name == "content_block_delta" else {}
    return d.get("text"), d.get("thinking")


def engine_error_body(e: "EngineFault", anthropic: bool = False) -> dict:
    """The 422's body: OpenAI's error object, or Anthropic's, with the text written before the error."""
    err = {"type": "engine_error", "message": died_text(e), "partial_text": e.partial_text}
    if e.partial_reasoning:
        err["partial_reasoning"] = e.partial_reasoning
    if anthropic:
        return {"type": "error", "error": err}
    return {"error": {**err, "code": "engine_error"}}


def died_text(e: Exception) -> str:
    """An EngineDied's message for a client: the engine starts again with the next request - unless it is an
    EngineFault that left the engine running (it says what happened itself)."""
    return str(e) if isinstance(e, EngineFault) and not e.restarts else f"{e}; the next request restarts it"


class ContextOverflow(ValueError):
    """A request too long for the context (rejected, never truncated): a 400 with OpenAI's error code and wording -
    "maximum context length is N tokens" - which OpenAI-compatible clients (opencode, pi-ai, OpenClaw) recognise as a
    context overflow and answer by compacting the conversation (#432)."""
    code = "context_length_exceeded"


def error_body(e: Exception, kind: str = "invalid_request_error") -> dict:
    """An error response's body: OpenAI's shape, with the exception's `code` when it has one (ContextOverflow)."""
    err = {"type": kind, "message": str(e)}
    if getattr(e, "code", None):
        err["code"] = e.code
    return {"error": err}


# the engine's ERR when a route met a NaN or an infinity (Glm5Model::route_ok): it has dropped that conversation's state
NONFINITE = "non-finite"

# what Service._sliced yields when the loop guard ends an answer (a loop that came back): run() ends it, "stop"
LOOP_STOP = object()
SEGMENT = object()          # separates one engine call's tokens from the next's in segments() (run's drain)
# ... and the answer it gets when that happens before any answer text (never a silent end after the thinking)
LOOP_STOP_NOTE = "(The answer was stopped: the model kept repeating itself.)"
# An answer that came apart into its own markers (#Qwen4 at temperature 1.0): literal think/chat tags written as text,
# among fragments.  Service.run ends the turn with LOOP_STOP_NOTE - this many of them, and most of what is left is
# not letters (an answer about markers, code or a quoted template is mostly letters: no word salad).
SALAD_TAGS = ("</think>", "<think>", "<|im_start|>")
SALAD_TAGS_MIN = 3


def answer_salad(text: str) -> bool:
    """An answer that is a salad of literal think/chat markers and fragments: SALAD_TAGS_MIN or more markers in it,
    and fewer than half of what is left (the markers taken out), white space aside, letters."""
    markers = sum(text.count(tag) for tag in SALAD_TAGS)
    if markers < SALAD_TAGS_MIN:
        return False
    for tag in SALAD_TAGS:
        text = text.replace(tag, " ")
    visible = sum(1 for c in text if not c.isspace())
    return visible > 0 and sum(1 for c in text if c.isalpha()) * 2 < visible


# a request's max_tokens lowers the thinking budget only at or below this (Service.run)
THINK_TINY_LIMIT = 1024
# NemoChonk (Mistral 5 Nano) thinks at length (5-6K tokens on coding tasks): even with no configured thinking budget,
# a client max_tokens at or below this keeps an answer reserve and closes [THINK] cleanly at a sentence end.
NC_THINK_RESERVE_LIMIT = 4096
# A reasoning block that reaches the thinking budget is closed at the end of its sentence or line, not mid-sentence
# (#613: an agent's turn closed in the middle of a formula, and the answer after it was garbled): Service._sliced
# closes it at the first boundary past the budget, and the engine's own close (its think_budget) only comes this many
# tokens later, for reasoning with no boundary at all - at most half the room the request's max_tokens leaves after
# the budget, so the answer keeps the rest.
THINK_GRACE = 512
# GLM-5.3's long budget for a request that asks for Max itself (Service.think_budget_max; the owner, 2026-11-07) goes
# only as far as the request's room allows - its max_tokens, or the context left - while this much of it stays for the
# answer (the room the default budget leaves at a 64K context), and never below the budget every other level gets: a
# Max answer never thinks until the limit where the default budget would have left room to answer.
THINK_LONG_RESERVE = 32768
# A model that writes the server's own markers inside its thinking (it quotes them while it works on them) ends the
# engine there: the engine stops at its end-of-sequence token, the server at its stop markers - and the agent dies
# mid-thinking.  Inside the thinking such a marker is the model's text, not the turn's end: the server skips it, and
# at the engine's own EOS token it goes on from the quote with this note as the server's (Service.run), at most
# THINK_RESTARTS times.  The answer's own markers still end the turn, in the answer.
THINK_RESTARTS = 2
# #1286: after a thinking budget's close, GLM's own second </think> in the answer ends the thinking there
# (OutputParser.late_close; a whole Chat Completions reply moves the text before it to reasoning_content)
LATE_CLOSE = os.environ.get("MAYA_LATE_CLOSE", "1") != "0"
THINK_NOTE = ("[The server's note, not the user: your thinking was cut off there - an end-of-turn marker written "
              "inside the thinking is a quote, not the turn's end. Do not stop: go on with the thinking, right where "
              "it stopped.]")
# Inkling 2, thinking off, a picture in the request (Service.prepare): the prompt opens the model's own thinking
# segment, and run() leaves that reasoning out of the answer.  This is that prompt's end - and run()'s sign for it.
IK2_HIDDEN_THINK = "<|message_model|><|content_thinking|>"
# Inkling 2, thinking off, text (Service.prepare): the prompt opens the answer's text segment.  The model may still
# write a note of its reasoning there and answer in a second message: run() reads that note as the reasoning
# (OutputParser's inkling_note, InklingRewriter's `note`).
IK2_TEXT_PREFILL = "<|message_model|><|content_text|>"


def without_reasoning(answer):
    """Service.run's events without the reasoning's (Inkling 2's hidden thinking); closed with it."""
    try:
        for item in answer:
            if not (isinstance(item, tuple) and item[0] == "event" and getattr(item[1], "kind", None) == "reasoning"):
                yield item
    finally:
        answer.close()


# DeepSeek can close its thinking early, go on thinking in the answer and close a second time before the real answer
# (#1392).  The end-of-thinking token's text is dropped (no literal tag in the answer), so the server itself moves what
# came between the two closes into the reasoning: after a close, the answer's first text is held back - up to
# THINK_RECLOSE_HOLD characters, a tool call, or a new thinking - and a second close turns what was held into reasoning.
# Text beyond the hold has gone out already and stays the answer's.  The tokens are the same; only their label moves.
# MAYA_THINK_RECLOSE_HOLD=0: no hold (as before).
THINK_RECLOSE_HOLD = max(0, int(os.environ.get("MAYA_THINK_RECLOSE_HOLD") or 400))
THINK_CLOSED = "think_closed"       # _answer's own item: (THINK_CLOSED, tokens so far); never leaves run()


def reclose_as_reasoning(answer, limit: int | None = None):
    """Service.run's items with DeepSeek's second end-of-thinking handled (see THINK_RECLOSE_HOLD); closed with it."""
    limit = THINK_RECLOSE_HOLD if limit is None else limit
    state, held, size, at, moved = "idle", [], 0, 0, 0     # idle -> hold (after a close) -> spent (the hold overflowed)

    def out():
        nonlocal held, size
        evs, held, size = held, [], 0
        return [("event", ev) for ev in evs]
    try:
        for item in answer:
            kind, value = item if isinstance(item, tuple) and len(item) == 2 else (None, None)
            if kind == THINK_CLOSED:
                if limit <= 0:
                    continue
                if state == "hold" and held:
                    # closed again with nothing but text since the last close: that text was thinking
                    print(f"[maya] thinking closed a second time after {value - at} tokens: they go to the reasoning",
                          flush=True)
                    for ev in held:
                        yield "event", dataclasses.replace(ev, kind="reasoning")
                    moved += value - at
                    held, size = [], 0
                elif state == "spent":
                    print("[maya] thinking closed a second time after more text than is held back: that text stays "
                          "the answer's", flush=True)
                    continue
                state, at = "hold", value
                continue
            if state == "hold" and kind == "event" and value.kind == "content":
                held.append(value)
                size += len(value.text or "")
                if size > limit:
                    yield from out()
                    state = "spent"
                continue
            if kind == "event" and value.kind != "content":
                if state == "hold" and (held or value.kind != "reasoning"):
                    yield from out()                       # (a call, or a new thinking: what was held is the answer)
                    state = "idle"
                elif state == "spent" and value.kind == "reasoning":
                    state = "idle"
            elif kind == "done":
                yield from out()
                if moved and isinstance(value, dict) and value.get("reasoning_tokens") is not None:
                    value = {**value, "reasoning_tokens": min(value["reasoning_tokens"] + moved,
                                                              value.get("completion_tokens") or 0)}
                item = (kind, value)
            yield item
        yield from out()
    finally:
        answer.close()


# A model whose thinking ends the turn even after the restarts above leaves nothing for the answer; the turn goes out
# with a reasoning block and no content at all, which an agent client retries as an empty answer.  As the loop guard
# does (LOOP_STOP_NOTE), the turn says so in one line instead of ending empty.
THINK_STOP_NOTE = "(The answer was stopped: the model's thinking ended the turn without an answer.)"
_THINK_BOUNDARY = re.compile(r"(?:\n|(?<![\d.])[.!?][\"')\]]*|[。！？])[ \t]*$")


_WEAK_BOUNDARY = re.compile(r"[.!?][\"')\]]*[ \t]*")


def think_stop_tables(tok) -> str:
    """The engine's soft close (#746): the ids that end a sentence or line, as GEN keys - `think_stop` (the token's own
    text ends one), `think_weak` (a bare . ! ? : one only when the token before does not end in a digit or a dot) and
    `think_dig` (the tokens that end in a digit or a dot).  "" for a tokenizer with no token list."""
    n = len(getattr(tok, "tokens", None) or ())
    if not n:
        return ""
    stop, weak, dig = [], [], []
    for t in range(n):
        try:
            text = tok.decode([t])
        except Exception:
            continue
        if not text:
            continue
        if text[-1].isdigit() or text[-1] == ".":
            dig.append(t)
        if _WEAK_BOUNDARY.fullmatch(text):
            weak.append(t)
        elif think_boundary(text):
            stop.append(t)
    j = lambda v: ",".join(map(str, v))
    return f" think_stop={j(stop)} think_weak={j(weak)} think_dig={j(dig)}" if stop or weak else ""


def openings_left(starts: list[list[int]], written: list[int]) -> list[list[int]] | None:
    """GEN's starts= (the answer opens with one of these sequences: Service.prepare) for a later engine call of the
    same answer, after its tokens `written`: what the sequences it still matches have left - None once one is written
    whole, or none matches."""
    n = len(written)
    if any(q == written[:len(q)] for q in starts):
        return None
    return [q[n:] for q in starts if q[:n] == written and len(q) > n] or None


def think_boundary(text: str) -> bool:
    """The reasoning so far (its last characters will do) ends a line or a sentence: a newline, or . ! ? after
    something other than a digit or another dot (not "3." of "3.0", not "..."), closing quotes or brackets allowed
    after it."""
    return bool(_THINK_BOUNDARY.search(text))

# ---- log-probabilities (OpenAI's `logprobs` / `top_logprobs`; the DeepSeek engine's GEN logprobs=<n> and LP lines).
# The engine reports, for each token it writes, the token's logprob and its row's n most likely, from the model's
# softmax after the request's penalties, at temperature 1 and before top_k / top_p / min_p (OpenAI's convention: the
# same numbers whatever the request's temperature).  Only a request that asks gets them; an engine that does not say
# INFO logprobs=<n> is refused with a 400.
TOP_LOGPROBS_MAX = 20
LOGPROB_FLOOR = -9999.0           # OpenAI's logprob for a token the model gives no chance (-inf is no JSON number)


def logprobs_of(req: dict | None) -> int | None:
    """The engine's logprobs=<n> for a request (n alternatives a token, 0..20), None when it does not ask.
    OpenAI's chat completions: "logprobs": true asks, "top_logprobs" (0..20, 0 when absent) says how many alternatives;
    top_logprobs without logprobs true, or a value of the wrong type, is a 400 (ValueError) naming the field.  (The
    Responses API's include / top_logprobs arrive here in this form: serve/responses.py's normalize_request.)"""
    lp, top = (req or {}).get("logprobs"), (req or {}).get("top_logprobs")
    if lp is not None and not isinstance(lp, bool):
        raise ValueError("logprobs: true or false")
    if isinstance(top, str) and re.fullmatch(r"\s*\d+\s*", top):
        top = int(top)
    if top is not None:
        if isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= TOP_LOGPROBS_MAX:
            raise ValueError(f"top_logprobs: an integer from 0 to {TOP_LOGPROBS_MAX}")
        if lp is not True:
            raise ValueError("top_logprobs: it needs \"logprobs\": true")
    return (top or 0) if lp is True else None


def logprobs_asked(req: dict | None) -> int | None:
    """logprobs_of() for a request already checked (Service.check_request): None for one it would refuse."""
    try:
        return logprobs_of(req)
    except ValueError:
        return None


class LpToken(int):
    """A token id from an engine asked for logprobs: the id itself, as every token goes through the server (the stop
    ids, the loop guard, fair slices), with its LP line's figures in `lp` - (its logprob, [(id, logprob), ...] its
    row's most likely, most likely first) - or None when the engine wrote none for it."""
    lp = None


def parse_lp(fields: list[str]):
    """An LP line's fields after its tag (`LP [<rid>]`): `<id> <logprob> <id>:<logprob> ...` -> (id, logprob,
    [(id, logprob), ...]); None for a line that does not read (cut short)."""
    try:
        top = []
        for f in fields[2:]:
            i, _, v = f.partition(":")
            top.append((int(i), float(v)))
        return int(fields[0]), float(fields[1]), top
    except (IndexError, ValueError):
        return None


def lp_attach(tok: LpToken, fields: list[str]) -> LpToken:
    """The token's LP line (its fields after the tag) into tok.lp, when the line is that token's."""
    got = parse_lp(fields)
    if got is not None and got[0] == int(tok):
        tok.lp = (got[1], got[2])
    return tok


def engine_token(field: str) -> int:
    """A T line's id.  Below 0 it is no token: an engine whose sample failed (maya-ds4 before #619, or one an
    update could not rebuild) wrote -1 as one - an error for the request, never an id for the tokenizer and the
    loop guard (#805: an IndexError there ended a 351K-token prompt's request with a traceback)."""
    t = int(field)
    if t < 0:
        raise ValueError(f"the engine could not pick a token (it wrote the id {t}: its sampling failed - the engine's "
                         "log says why)")
    return t


def token_piece(tok, t: int) -> bytes:
    """One token's bytes (a logprobs entry's `bytes`): the tokenizer's own, else its decode; b"" for an id it lacks."""
    try:
        if hasattr(tok, "token_bytes"):
            return tok.token_bytes(int(t))
        return tok.decode([int(t)]).encode("utf-8")
    except (IndexError, KeyError, ValueError):
        return b""


def logprob_entry(tok, t, n_top: int) -> dict | None:
    """OpenAI's logprobs entry for token t - {token, logprob, bytes, top_logprobs: [{token, logprob, bytes}, ...]} -
    from its LP line (LpToken.lp; at most n_top alternatives); None for a token without one (the loop guard's own
    end of thinking).  A token split inside a UTF-8 character has the replacement character in `token` and its own
    bytes in `bytes`, as OpenAI's do."""
    lp = getattr(t, "lp", None)
    if lp is None:
        return None

    def piece(i, v):
        b = token_piece(tok, i)
        return {"token": b.decode("utf-8", "replace"), "logprob": v if math.isfinite(v) else LOGPROB_FLOOR,
                "bytes": list(b)}
    e = piece(int(t), lp[0])
    e["top_logprobs"] = [piece(i, v) for i, v in lp[1][:n_top]]
    return e


def model_management_setting(cfg: dict | None, env=None) -> bool:
    """llama.cpp's model management (/models/load, /models/unload, /models/sse: load the model, free its GPU memory,
    watch its state from an API client or a command): on unless the run config has "model_management": false or
    MAYA_MODEL_MANAGEMENT says 0 / off / false / no; the environment, when set, wins over the config."""
    on = ("1", "on", "true", "yes")
    env = os.environ if env is None else env
    v = maya_names.lookup(env, "MAYA_MODEL_MANAGEMENT")
    if v is not None and str(v).strip():
        return str(v).strip().lower() in on
    v = (cfg or {}).get("model_management")
    return bool(v) if v is not None else True


def web_ui_setting(cfg: dict | None, env=None) -> bool:
    """Maya's web page (/, /web/*, /fonts/*): on unless the run config has "web_ui": false or MAYA_WEB_UI says 0 / off /
    false / no - an API-only server (#1089: a backend behind a proxy and another chat front end); the environment, when
    set, wins over the config."""
    on = ("1", "on", "true", "yes")
    env = os.environ if env is None else env
    v = maya_names.lookup(env, "MAYA_WEB_UI")
    if v is not None and str(v).strip():
        return str(v).strip().lower() in on
    v = (cfg or {}).get("web_ui")
    return bool(v) if v is not None else True


def loop_guard_setting(cfg: dict | None, env=None) -> bool:
    """The loop guard (serve/loop_guard.py), on unless MAYA_LOOP_GUARD (MAYA_LOOP_GUARD) says 0 / off / false / no
    or the run config has "loop_guard": false; the environment, when set, wins over the config."""
    off = ("0", "off", "false", "no", "none")
    env = os.environ if env is None else env
    v = maya_names.lookup(env, "MAYA_LOOP_GUARD")   # (main: MAYA_* aliased, the config's env applied)
    if v is not None and str(v).strip():
        return str(v).strip().lower() not in off
    v = (cfg or {}).get("loop_guard")
    return str(v).strip().lower() not in off if isinstance(v, str) else v is not False and v != 0


def idle_unload_setting(cfg: dict | None, cli: float | None = None, env=None) -> float:
    """Seconds without a request before the engine unloads (--idle-unload, "idle_unload_s" in the run config, or the
    MAYA_IDLE_UNLOAD_S fallback so the setting survives dashboard model switches; 0 = never)."""
    if cli is not None:
        return max(0.0, float(cli))
    v = (cfg or {}).get("idle_unload_s")
    if v is not None:
        try:
            return max(0.0, float(v))
        except (TypeError, ValueError):
            return 0.0
    env = os.environ if env is None else env
    raw = maya_names.lookup(env, "MAYA_IDLE_UNLOAD_S")
    if raw is not None and str(raw).strip():
        try:
            return max(0.0, float(str(raw).strip()))
        except ValueError:
            return 0.0
    return 0.0


def client_stop_strings(req: dict | None) -> list[str]:
    """A request's own stop strings: OpenAI's "stop" (a string or a list) or Anthropic's "stop_sequences" (from
    Strata #454 - they were ignored, so a client that relied on them got text past its marker)."""
    s = (req or {}).get("stop")
    if s is None:
        s = (req or {}).get("stop_sequences")
    if isinstance(s, str):
        s = [s]
    return [x for x in s if isinstance(x, str) and x][:16] if isinstance(s, list) else []


# the penalties' window at most: what the engines count (GLM's and DeepSeek's samplers keep the last 4096 tokens) -
# a request's penalty_last_n / repeat_last_n of -1 (llama.cpp's "the whole context") asks for this
PENALTY_WINDOW_MAX = 4096

# a request's sampling fields and their JSON type (True: an integer); llama.cpp's names for two of them
SAMPLING_TYPES = (("temperature", False), ("top_p", False), ("min_p", False), ("presence_penalty", False),
                  ("frequency_penalty", False), ("repetition_penalty", False), ("top_k", True),
                  ("penalty_last_n", True), ("seed", True))


def _whole_token_count(value, name: str) -> int:
    """Parse a non-negative whole token count from a request field (int or integral float, never bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or \
            value != int(value):
        raise ValueError(f"{name}: an integer in 0..{maya_quants.THINK_BUDGET_MAX} is needed")
    n = int(value)
    if not 0 <= n <= maya_quants.THINK_BUDGET_MAX:
        raise ValueError(f"{name}: an integer in 0..{maya_quants.THINK_BUDGET_MAX} is needed")
    return n


def request_think_budget(req: dict | None) -> int | None:
    """Per-request thinking_budget / reasoning_budget (0 = no cap, 1..THINK_BUDGET_MAX = tokens), or None if unset."""
    if not isinstance(req, dict):
        return None
    tb, rb = req.get("thinking_budget"), req.get("reasoning_budget")
    tb = _whole_token_count(tb, "thinking_budget") if tb is not None else None
    rb = _whole_token_count(rb, "reasoning_budget") if rb is not None else None
    if tb is not None and rb is not None and tb != rb:
        raise ValueError("thinking_budget and reasoning_budget must match when both are set")
    return tb if tb is not None else rb


def request_answer_reserve(req: dict | None) -> int | None:
    """Per-request answer_reserve (tokens reserved for the final answer within max_tokens), or None if unset."""
    if not isinstance(req, dict):
        return None
    ar = req.get("answer_reserve")
    return _whole_token_count(ar, "answer_reserve") if ar is not None else None


def check_request_sampling(req: dict) -> None:
    """A request's sampling fields, read the way the run config's are, or a 400 (ValueError) that names the field.
    Some clients send numbers as strings ("temperature": "0.7"): read and used.  A value that cannot be read as its
    type ("temperature": "warm", "top_k": 40.5, "seed": true) is refused - before, it replaced the configured default
    and the engine line left it out, so the answer was silently greedy.  Ranges behave as before (a temperature <= 0 is
    greedy, top_k 0 or above 64 the widest list, a seed <= 0 none) and an absent or null field is not checked.
    llama.cpp's repeat_penalty / repeat_last_n are taken as repetition_penalty / penalty_last_n (those win); the window
    means what it means there (penalty_keys): 0 = no penalties, -1 = the whole context, below -1 refused."""
    if not isinstance(req, dict):
        return
    if req.get("repeat_penalty") is not None and req.get("repetition_penalty") is None:
        req["repetition_penalty"] = req["repeat_penalty"]
    window_key = "penalty_last_n"
    if req.get("penalty_last_n") is None and req.get("repeat_last_n") is not None:
        req["penalty_last_n"] = req["repeat_last_n"]
        window_key = "repeat_last_n"
    for key, integer in SAMPLING_TYPES:
        value = req.get(key)
        if value is None:
            continue
        what = f"{window_key if key == 'penalty_last_n' else key}: {'an integer' if integer else 'a number'}"
        if isinstance(value, str) and value.strip():
            try:
                num = float(value)
            except ValueError:
                raise ValueError(what) from None
            if num != num or num in (float("inf"), float("-inf")):
                raise ValueError(what)
            if integer:
                if num != int(num):
                    raise ValueError(what)
                num = int(num)
            elif re.fullmatch(r"\s*[+-]?\d+\s*", value):
                num = int(value)
            req[key] = value = num
        if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
            raise ValueError(what)
    if isinstance(req.get("penalty_last_n"), int) and req["penalty_last_n"] < -1:
        raise ValueError(f"{window_key}: -1 (the whole context), 0 (no penalties) or a positive number of tokens")
    guard = req.get("loop_guard")                   # the loop guard for this request only (serve/loop_guard.py)
    if guard is not None and not isinstance(guard, bool):
        if isinstance(guard, str) and guard.strip().lower() in ("true", "false", "on", "off", "1", "0"):
            req["loop_guard"] = guard.strip().lower() in ("true", "on", "1")
        elif isinstance(guard, int) and guard in (0, 1):
            req["loop_guard"] = bool(guard)
        else:
            raise ValueError("loop_guard: true or false")


def logit_bias_of(value, vocab_size: int | None = None) -> dict[int, float]:
    """OpenAI's logit_bias - {"<token id>": bias, ...}, bias -100..100 - as {id: bias}; {} for none.  A bias of -100
    bans the token.  Anything else is a 400 (ValueError) naming the field, before anything is sent."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError('logit_bias: an object of {"<token id>": bias}')
    out = {}
    for token, bias in value.items():
        if isinstance(token, bool) or not re.fullmatch(r"[0-9]+", str(token)):
            raise ValueError("logit_bias: token ids are non-negative integers")
        tid = int(token)
        if tid > 2 ** 31 - 1 or (vocab_size and tid >= vocab_size):
            raise ValueError(f"logit_bias: token {tid} is outside the model's vocabulary")
        if isinstance(bias, str):
            try:
                bias = float(bias)
            except ValueError:
                raise ValueError("logit_bias: biases are numbers from -100 to 100") from None
        if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not -100 <= bias <= 100:
            raise ValueError("logit_bias: biases are numbers from -100 to 100")
        out[tid] = float(bias)
    if vocab_size and sum(b <= -100 for b in out.values()) >= vocab_size:
        raise ValueError("logit_bias: it cannot ban the whole vocabulary")
    return out


# A FROZEN engine (Strata #1317).  Silence alone proves nothing: on a slow PC the engine reads a long prompt chunk for
# minutes without a line.  But one that prints nothing for ENGINE_STALL_S and in that time uses no CPU, reads or writes
# no disk and leaves its GPUs idle is not slow, it is stuck (a deadlock, a driver stall), and waiting cannot help: it is
# ended, the request gets an error, and the next request starts it again.  One that is silent but working is never
# ended.  MAYA_ENGINE_STALL_S sets it (0 = off); it needs psutil (setup installs it), without it nothing is ended.
def _stall_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("MAYA_ENGINE_STALL_S", "90")))
    except ValueError:
        return 90.0


ENGINE_STALL_S = _stall_seconds()
# A request whose OWN lines stop (T / PP / DONE / ERR for its rid) is not slow, it is lost: the engine is working on
# other requests, so the engine-wide stall check above never fires, and this one waited for a line that no longer came
# while it held its place in the FIFO - four of those under --parallel and every request behind them waited for ever
# (nothing was logged, nothing expired).  After REQUEST_QUIET_S with no line of its own the request ends with an error
# (its place is given back) and the timeout is logged.  A prompt read reports PP lines as it goes, so quiet means lost,
# not busy; the waiting requests an engine admits later print "waits for a context" ... and 900 s is far past any read.
def _quiet_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("MAYA_REQUEST_QUIET_S", "900")))
    except ValueError:
        return 900.0


REQUEST_QUIET_S = _quiet_seconds()


# The longest a stopped request's own lines (T / PP / DONE) are waited for when it is drained after a cancel with
# --parallel: a STOP an engine does not honour (or a rid it has already let go) would otherwise hold the FIFO place for
# ever.  With one conversation the drain waits for the DONE (its lines share one queue with the next request's) and
# this is only when it says it is still waiting; a stuck engine there is ended by the stall watchdog (ENGINE_STALL_S).
def _drain_seconds() -> float:
    try:
        return max(1.0, float(os.environ.get("MAYA_DRAIN_S", "60")))
    except ValueError:
        return 60.0


DRAIN_S = _drain_seconds()
CANCEL_POLL_S = 0.2         # --parallel: how often a request waiting for its engine's next line looks at its cancel
STALL_CPU_SHARE = 0.02      # the engine may use 2% of one core over the window and still count as stuck: its idle
                            # threads' polls (the GLM service threads sleep 2 ms at a time when quiet); work is cores
STALL_IO_EPS_B = 1 << 20    # bytes it may read or write in that window
STALL_GPU_BUSY = 5.0        # a GPU busier than this (%, NVML) is work


def engine_frozen(base: tuple[float, int], now: tuple[float, int], window_s: float) -> bool:
    """True when two (CPU seconds, disk bytes) samples of the engine process, window_s apart, show no work between."""
    return (now[0] - base[0]) <= max(0.5, STALL_CPU_SHARE * window_s) and (now[1] - base[1]) <= STALL_IO_EPS_B


# MAYA_DS4_RESTORE_POINTS (4): the DeepSeek engine keeps restore points where a later prompt is likely to leave this
# one - its GEN line carries marks=<pos>,..., tail=<pos> and shared=<pos> - besides the end of the last prompt, the
# position before it and the anchor it keeps anyway.  N (1-16) turns them on, and is also the engine's cap a
# conversation (it reads the same setting); 0: no keys, every GEN line as before.  MAYA_DS4_RESTORE_TAIL (512): how far
# before the prompt's end the tail point sits (0: none); it goes as tail=, not in marks=, because the engine leaves it
# out where its read stop costs more than reading those tokens again (most experts outside VRAM, #668).
RESTORE_LEAST = 1024        # no point before this many tokens: such a start is read again in about the time a point costs


def restore_point_settings(env=None) -> tuple[bool, int]:
    """(on, tail) from MAYA_DS4_RESTORE_POINTS and MAYA_DS4_RESTORE_TAIL (as the code reads them: maya_names)."""
    env = os.environ if env is None else env

    def whole(name, default):
        try:
            return max(0, int(str(env.get(maya_names.read_as(name), default)).strip()))
        except ValueError:
            return default
    return whole("MAYA_DS4_RESTORE_POINTS", 4) > 0, whole("MAYA_DS4_RESTORE_TAIL", 512)


def deepseek_restore_points(ids, user_id, system_id=None, tail=512, least=RESTORE_LEAST) -> dict:
    """Where the DeepSeek engine keeps restore points for this prompt -> {"marks": [pos, ...], "tail": pos, "shared":
    pos} (any may be missing; {}: none).  From the prompt's ids as the template wrote them: a turn opens with its role's special
    token (<｜User｜>, a tool result's turn too; <｜System｜> for a system message after the first user turn), and text
    inside a message never encodes to one (render_ids), so the positions are the template's own.

    - the start of the last user turn: its last message edited, or sent again after another answer, goes back there;
    - "tail": `tail` tokens before the end, when the last turn is longer than that: a new question after the same long
      document in the same message (the engine keeps it where its read stop costs less than reading those tokens);
    - "shared": the end of the system prompt and its tools (the first user turn): another conversation behind the same
      start goes back there, and the engine gives that point up last.
    Positions under `least` are left out: a start that short is read again in about the time a point costs."""
    if user_id is None or len(ids) < 2:
        return {}
    first = last = None
    for i, t in enumerate(ids):
        if t == user_id:
            first = i if first is None else first
            last = i
        elif t == system_id and first is not None:
            last = i
    marks, out = [], {}
    if first is not None and first >= least:
        out["shared"] = first
    if last is not None and last >= least and last != first:
        marks.append(last)
    t = len(ids) - tail
    if tail > 0 and t >= least and (last is None or t > last):
        out["tail"] = t
    if marks:
        out["marks"] = sorted(marks)
    return out


def ling_restore_points(ids, human_seq, tail=512, least=RESTORE_LEAST) -> dict:
    """Ling-3.2-air restore points: shared system+tools prefix (first <role>HUMAN</role>), last user turn,
    and optional tail point before the end.  maya-ling also checkpoints every 16K and persists restore points."""
    if not human_seq or len(ids) < len(human_seq) + 2:
        return {}
    m = len(human_seq)
    first = last = None
    h0 = human_seq[0]
    for i in range(len(ids) - m + 1):
        if ids[i] == h0 and ids[i : i + m] == human_seq:
            first = i if first is None else first
            last = i
    marks, out = [], {}
    if first is not None and first >= least:
        out["shared"] = first
    if last is not None and last >= least and last != first:
        marks.append(last)
    t = len(ids) - tail
    if tail > 0 and t >= least and (last is None or t > last):
        out["tail"] = t
    if marks:
        out["marks"] = sorted(marks)
    return out


HY4_MEASURE_LEFT = re.compile(r"measuring this PC: (\d+) of (\d+) choices done in \d+ s - about (\d+) s more")
# (roughly how long maya-hy4's first-start measurements take - measured on a GPU holding the whole model and on GPUs
#  with the CPU lane; tools/setup_bridge.py's HY4_TRIAL_TIME / HY4_LANE_TIME are the same)
HY4_TRIAL_TIME = {2: "about a minute", 3: "one to two minutes"}
HY4_LANE_TIME = "one minute"


def hy4_measure_said(line: str) -> str:
    """maya-hy4's "measuring this PC once" line in plain words, with roughly how long it takes on this kind of PC
    (tools/setup_bridge.py's measure_said says the same): the drafting trial - each choice loaded and timed on a few
    short answers - or the CPU lane's 4-bit copies and the prompt route."""
    if "before the first answer: drafting" in line:
        m = re.search(r"drafting \(([^:()]*):", line)
        n = len(m.group(1).split(", ")) if m else 3
        return (f"which drafting answers fastest - {n} choices, each loaded and timed on a few short answers, roughly "
                f"{HY4_TRIAL_TIME.get(n, HY4_TRIAL_TIME[3])}")
    return "the CPU lane's 4-bit copies and the prompt route, roughly " + HY4_LANE_TIME


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)

    say("weights", "[maya] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line:
                    say("arena", f"[maya] loading the experts into RAM ({size}) and locking part of them for the GPU.\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait and don't close this window; the browser opens when it is ready.")
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[maya] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[maya] filling the GPU's expert cache ({n}) ...")
                elif "session is up" in line:
                    say("up", "[maya] almost ready ...")
                elif "measuring this PC once, before the first answer:" in line:   # (maya-hy4's first start here)
                    drafting = "before the first answer: drafting" in line
                    say("measure-" + ("draft" if drafting else "lane"),
                        f"[maya] the first start on this PC measures it once before it is ready: {hy4_measure_said(line)};"
                        " the next starts skip this")
                elif m := HY4_MEASURE_LEFT.search(line):   # (... at this PC's own pace, after each drafting choice)
                    say("measure-left" + m.group(1), f"[maya] measuring this PC: {m.group(1)} of {m.group(2)} choices "
                                                     f"done - about {m.group(3)} s more")
                elif "WARNING - " in line:   # the engine's own (e.g. Windows' commit limit capping the RAM tier)
                    print("[maya] WARNING: " + line.split("WARNING - ", 1)[1].strip(), flush=True)
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[maya] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


_HOST_OOM_RE = re.compile(
    r"std::bad_alloc|\b(?:cudaHostAlloc|cudaMallocHost|hipHostMalloc|hipHostAlloc|malloc_host|"
    r"VirtualAlloc|posix_memalign)\b|ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY|"
    r"\bout of host memory\b|\bhost (?:memory|buffer|allocation)\b|"
    r"\bsystem ram\b|\bpinned host\b|\bpagefile\b|\bcommit limit\b|\bmmap failed\b",
    re.I,
)
_RECOVERED_WARN_RE = re.compile(
    r"\bWARNING\b|can fail with out of memory|stages them as before|falling back|recovered|skipped",
    re.I,
)
_GPU_OOM_DIRECT = re.compile(
    r"cudaErrorMemoryAllocation|hipErrorOutOfMemory|CL_MEM_OBJECT_ALLOCATION_FAILURE|"
    r"ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY|PI_ERROR_OUT_OF_DEVICE_MEMORY|UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY|"
    r"this GPU is full|scratch did not allocate|"
    r"\b(?:cudaMalloc|hipMalloc|cudaMallocAsync|hipMallocAsync)\b.*"
    r"(?:out of memory|cudaErrorMemoryAllocation|hipErrorOutOfMemory|memory allocation)",
    re.I,
)
_GPU_OOM_CTX = re.compile(
    r"\b(?:cuda\d*|hip|sycl|level[\s_-]?zero|gpu\s*\d*|vram|cublas|rocblas|exl3|launch)\b",
    re.I,
)
_GPU_OOM_EXPLICIT_DEV_TEXT = re.compile(r"\bout of (?:gpu|device|video)\s+memory\b|\bout of vram\b", re.I)
_GPU_OOM_TEXT = re.compile(r"\bout of memory\b", re.I)


def gpu_oom_line(tail: str) -> str:
    """Return the last terminal engine log line indicating GPU VRAM exhaustion, or '' if none (#1912)."""
    for raw in reversed(tail.splitlines()):
        ln = raw.strip()
        if not ln:
            continue
        # Stop at the previous completed request so earlier warnings cannot mask a later unrelated exit.
        if "[maya] done:" in ln or ln.startswith("DONE "):
            break
        if "[maya]" in ln or "dmesg" in ln or "running out of RAM" in ln:
            continue
        if _RECOVERED_WARN_RE.search(ln) or _HOST_OOM_RE.search(ln):
            continue
        if _GPU_OOM_DIRECT.search(ln) or _GPU_OOM_EXPLICIT_DEV_TEXT.search(ln):
            return ln
        if _GPU_OOM_TEXT.search(ln) and _GPU_OOM_CTX.search(ln):
            return ln
    return ""


# GLM link mode: helper lifecycle and error lines written to engine stderr (not server stdout). Forwarding them
# with the "[maya] " prefix puts helper health status and error details into the container log for each run.
HELPER_RELAY = ("glm helper link: started ", "glm helper link: ready ", "glm helper link: FAILED: ")


# Shared prefix between the stderr line and engine ERR response (see src/core/glm_helper_health.hpp).
HELPER_FAILED_PREFIX = "glm helper link: FAILED: "


class HelperRelay:
    """Tails the engine log from `offset` and prints matching HELPER_RELAY lines to stdout.

    A background poller thread runs continuously while `drain()` performs a mutex-serialized synchronous catch-up
    before returning engine errors or stopping the engine so FAILED lines appear before HTTP error responses without
    duplicate output.
    """

    def __init__(self, log_path: str, offset: int, proc, poll: float = 0.5):
        self.log_path = log_path
        self.pos = offset
        self.proc = proc
        self.poll = poll
        self.carry = b""
        self.lock = threading.Lock()

    def drain(self) -> None:
        with self.lock:
            try:
                with open(self.log_path, "rb") as f:
                    f.seek(self.pos)
                    chunk = f.read()
            except OSError:
                return
            self.pos += len(chunk)
            *lines, self.carry = (self.carry + chunk).split(b"\n")
            for raw in lines:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith(HELPER_RELAY):
                    print("[maya] " + line, flush=True)

    def run(self) -> None:
        while True:
            ended = self.proc.poll() is not None
            self.drain()
            if ended:
                break
            time.sleep(self.poll)


def relay_helper_lines(log_path: str, offset: int, proc, poll: float = 0.5) -> None:
    """Run a standalone HelperRelay poller loop for callers without a StrataEngine."""
    HelperRelay(log_path, offset, proc, poll).run()


class StrataEngine:
    """The resident engine: `strata --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """

    gpu_busy = None   # () -> bool: the engine's GPUs are working (the service's telemetry); kept across restarts
    multi = 0         # READY ... multi=<n> (set per start; the class default for engines built without __init__)

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None):
        # The assignment in build_runtime (and a direct restart) has not yet
        # returned an engine to its caller. Own the handle here, even if READY
        # parsing, a callback or cancellation raises during construction.
        self.proc = None
        self.log = subprocess.DEVNULL
        self._loading = threading.Event()
        self._ready_timer = None
        try:
            self._initialize(exe, args, cwd, log, env)
        except BaseException:
            self.ended = True
            try:
                try:
                    grace = min(5.0, float(os.environ.get("MAYA_ENGINE_QUIT_S") or 50))
                except ValueError:
                    # Invalid shutdown config must not skip cleanup or mask
                    # the original startup failure/cancellation.
                    grace = 5.0
                runtime_process.abort(self.proc, grace=grace)
            finally:
                if self.log is not subprocess.DEVNULL:
                    self.log.close()
            raise
        finally:
            self._loading.set()
            if self._ready_timer is not None:
                self._ready_timer.cancel()

    def _initialize(self, exe, args, cwd, log, env):
        self.spawn = (exe, list(args), cwd, log, env)   # to start it again after it died (issue #27)
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack")}
        self.model_path = paths.get("--native") or paths.get("--pack", "pack/full")
        self.log_path = log
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        loading = self._loading                         # set once READY, or if construction fails
        log_start = os.path.getsize(log) if log else 0
        if log:
            threading.Thread(target=narrate_start, args=(log, log_start, args, loading),
                             daemon=True).start()
        if Path(str(exe)).stem.lower() == "maya-hy4":   # (the Models page: the cards' VRAM in use without the engine's own)
            models.hy4_note_before_start()
        self.proc = runtime_process.popen([exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, encoding="utf-8", bufsize=1, env=env)
        track_spawned(self.proc)
        self.helper_relay = HelperRelay(log, log_start, self.proc) if log else None
        if self.helper_relay is not None:
            threading.Thread(target=self.helper_relay.run, daemon=True).start()
        self.max_context = 0
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.can_pause = False           # ... and PAUSE: a STOP that keeps the state with what was written (fair slices)
        self.multi = 0                   # READY ... multi=<n>: n conversations at once (requests tagged rid=<id>)
        self._routes: dict[int, queue.Queue] = {}       # rid -> its lines (multi)
        self._routes_lock = threading.Lock()
        self._rids = itertools.count(1)
        self._tls = threading.local()                   # the request this thread is generating (pause())
        self.last = {}
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.vram = []                   # VRAM lines: what each part holds on its GPU (the Monitor's GPU map)
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total, reuse, ms) prompt progress while a prompt is read, from PP lines
        self.stat = None                 # latest STAT line (cleared on reload/restart so Monitor tiers never go stale)
        self.stat_history = collections.deque(maxlen=120)
        # (a start that hangs - a GPU driver wedged, a disk gone - left this read blocked forever, and the request
        #  thread held its FIFO seat just as long: with capacity 1 every request after it queued behind a start that
        #  would never come.  A generous ceiling (the all-RAM recipe's slowest measured start is ~6 minutes) that
        #  kills the hung child - the read then ends, and the "exited before it was ready" error answers the request)
        ready_s = float(os.environ.get("MAYA_START_TIMEOUT_S") or 1200)

        def _ready_expired() -> None:
            if self.max_context <= 0:
                print(f"[maya] the engine did not become ready in {ready_s:g} s: killing it "
                      "(a wedged start - see the engine's log)", flush=True)
                try:
                    runtime_process.kill(self.proc)  # includes a native helper holding stdout open
                except OSError:
                    pass

        ready_timer = self._ready_timer = threading.Timer(ready_s, _ready_expired)
        ready_timer.daemon = True
        ready_timer.start()
        try:                             # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        try:
            for line in self.proc.stdout:
                if line.startswith("NOTE "):
                    print("[maya] " + line[5:].strip(), flush=True)
                if line.startswith("INFO "):
                    for kv in line.split()[1:]:
                        k, eq, v = kv.partition("=")
                        if not eq or not k:      # (a sentence after INFO - maya-ik2's "INFO hand-offs between GPUs: ..."
                            continue             #  - is not facts: its words were the engine card's keys)
                        self.info[k] = int(v) if v.lstrip("-").isdigit() else v
                if line.startswith("VRAM "):
                    part = gpu_map.parse(line)
                    if part:
                        self.vram.append(part)
                if line.startswith("READY"):
                    f = line.split()
                    self.max_context = int(f[1])
                    self.can_stop = "stop" in f[2:]
                    self.can_pause = "pause" in f[2:]
                    self.multi = next((int(x[6:]) for x in f[2:] if x.startswith("multi=") and x[6:].isdigit()), 0)
                    break
        finally:
            ready_timer.cancel()
        loading.set()
        if self.max_context <= 0:
            # EOF ends the protocol, not necessarily the process. __init__ owns
            # failed startup cleanup and reaps it before returning the failure.
            if self.helper_relay is not None:
                self.helper_relay.drain()
            self.ended = True
            raise RuntimeError("the engine exited before it was ready" + (f" (see {log})" if log else ""))
        # (#1026) a start that came out short of its VRAM reserve (maya-ds4: INFO reserve_short=<MiB>) - the engine
        # measured what it allocates after its experts' plan and keeps that free from its next start on: started
        # once more now, so the first start after an update or a new setting never serves with the reserve used up
        if self.info.get("reserve_short") and not (env or os.environ).get("MAYA_RESERVE_RESTARTED"):
            print(f"[maya] this start came out short of the VRAM reserve: the engine starts once more and keeps "
                  f"{self.info['reserve_short']} MiB more free beside it (measured on this PC)", flush=True)
            self.close()
            if self.log is not subprocess.DEVNULL:
                self.log.close()
            self.__init__(exe, args, cwd, log, dict(env if env is not None else os.environ, MAYA_RESERVE_RESTARTED="1"))
            return
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        if log:
            self._context_cost(log_start)
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc, self.lines), daemon=True).start()

    def _context_cost(self, offset: int):
        """What this start's context costs in VRAM, from the GLM engine's own start lines ("CUDA0 VRAM before the
        expert pool: ... state/KV (32768 ctx) 0.66"), summed over its GPUs: the dashboard scales it to the context
        sizes it offers (measured here, so it fits this model, this split and these cards)."""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(offset)
                text = f.read(8 << 20).decode("utf-8", "replace")
        except OSError:
            return
        per = {}
        for m in re.finditer(r"\b((?:CUDA|HIP)\d+) VRAM before the expert pool:.*?state/KV \((\d+) ctx\) ([\d.]+)", text):
            per[m.group(1)] = (int(m.group(2)), float(m.group(3)))
        if per:
            self.info["kv_ctx"] = max(c for c, _ in per.values())
            self.info["kv_gb"] = round(sum(g for _, g in per.values()), 3)

    def set_context(self, n: int):
        """The next start's context: --max-context in the command (restart() runs it)."""
        exe, args, cwd, log, env = self.spawn
        args = list(args)
        if "--max-context" in args[:-1]:
            args[args.index("--max-context") + 1] = str(int(n))
        elif "--ctx" in args[:-1] and Path(str(exe)).name.startswith("maya-ling"):   # (maya-ling's own name for it)
            args[args.index("--ctx") + 1] = str(int(n))
        else:
            args += ["--max-context", str(int(n))]
        self.spawn = (exe, args, cwd, log, env)

    def engine_error(self, text: str) -> Exception:
        """Convert an engine ERR line to an exception after draining helper log lines.

        Helper failures prefixed with HELPER_FAILED_PREFIX map to EngineFault (HTTP 422, or 503 once output has
        started) rather than ValueError (HTTP 400).
        """
        if getattr(self, "helper_relay", None) is not None:
            self.helper_relay.drain()
        return EngineFault(text) if text.startswith(HELPER_FAILED_PREFIX) else ValueError(text)

    def stop(self, timeout: float = 60.0):
        """Ask the engine to end (QUIT: it frees its GPU memory itself), and end it if it does not in time - then wait
        until the GPUs have that memory back."""
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=timeout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            try:
                self.proc.kill()
                self.proc.wait(timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.ended = True
        wait_gpu_release(self.proc.pid)

    def _pump(self, proc=None, lines=None):
        # This start's process and line queue: a later start (restart) has its own.  An engine's output can close
        # well after a new one started - GLM's link mode: the AMD GPU's helper program shares the lead's output and
        # ends a little after it - and that late end must not mark the NEW engine ended (every request then started
        # the engine again, about a minute each)
        proc = proc if proc is not None else self.proc
        lines = lines if lines is not None else self.lines
        for line in proc.stdout:
            if proc is not self.proc:                   # replaced: what is left of its output is nobody's
                continue
            if line.startswith("VRAM "):
                self._vram_line(line)
                continue
            # END (maya-ds4, ahead of a request's DONE): a GPU's state is unknown and the engine ends once that DONE
            # is out - taken as ended now, so the next request, even one already waiting, starts a fresh engine
            # instead of writing to this one while it exits
            if line.startswith("END "):
                print("[maya] " + line[4:].strip(), flush=True)
                m = END_REASON.search(line)             # (its reason goes into the request's error: EngineFault)
                self.end_reason = m.group(1).strip() if m else ""
                self.ended = True
                continue
            if self.multi and self._route(line):
                continue
            lines.put(line)
        if proc is not self.proc:                       # an engine already replaced: the running one is not ended
            return
        self.ended = True                               # its output closed: it is gone, even before the OS says so
        lines.put(None)
        with self._routes_lock:
            for q in self._routes.values():
                q.put(None)

    def _vram_line(self, line: str) -> None:
        """A VRAM line after the start (maya-ds4: its vision tower's room taken for a request's pictures, then given
        back): the Monitor's map of that GPU follows it."""
        part = gpu_map.parse(line)
        if part:
            self.vram = [part if v.get("dev") == part["dev"] else v for v in self.vram]

    _TAGGED = ("T ", "LP ", "PP ", "DP ", "DONE ", "ERR ")

    def _route(self, line: str) -> bool:
        """Several conversations at once: a request's own lines (T / LP / PP / DP / DONE / ERR <rid> ...) go to its queue, the
        engine's (STAT, NOTE) are handled here; True when the line was taken."""
        if line.startswith(self._TAGGED):
            f = line.split(None, 2)
            if len(f) >= 2 and f[1].isdigit():
                with self._routes_lock:
                    q = self._routes.get(int(f[1]))
                if q is not None:
                    q.put(line)
                    return True
                return line.startswith(("T ", "LP ", "PP ", "DP ", "DONE "))   # a request already gone: dropped
            return False
        if line.startswith("STAT "):
            self._parse_stat(line)
            return True
        if line.startswith("NOTE "):
            print("[maya] " + line[5:].strip(), flush=True)
            if line.startswith("NOTE reuse-check "):
                self._reuse_note(line)
            return True
        return False

    def _reuse_note(self, line: str, turns=None) -> None:
        """MAYA_REUSE_CHECK=1: the engine's reuse-check line (maya-ds4's DS4_REUSE_CHECK=1) read against its
        request's turns (Service.reuse_turns; one conversation: `turns`, --parallel: by its rid) - the line that says
        which turn its first difference falls in.  Never raises: it runs on the engine's output thread."""
        if not reuse_check_on():
            return
        try:
            f = dict(kv.split("=", 1) for kv in line.split()[2:] if "=" in kv)
            rid = int(f.get("rid", "-1"))
            if turns is None:
                turns = self.__dict__.get("_reuse_turns", {}).get(rid)
            if not turns:
                return
            print(reuse_check_text(turns["turns"], turns["n"], int(f["first_diff"]), rid, int(f.get("reused", "-1"))),
                  flush=True)
        except Exception as e:   # (a line this server does not know: said, never fatal)
            print(f"[maya] reuse-check: the engine's line was not read ({type(e).__name__})", flush=True)

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), a GPU's fault it
        caught after a request (exit 3), a signal from outside, an abort (a failed check, its log line), else RAM."""
        tail = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                tail = f.read().decode("utf-8", "replace")
        except (OSError, TypeError):
            pass
        for line in reversed(tail.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - please report it at github.com/mw00/project-maya/issues.")
            if "a GPU's state is unknown" in line:
                return ("The engine stopped itself because a GPU took a fault inside a kernel (an illegal address or "
                        "the like), after which that GPU's state is lost; a fresh engine starts with the next request. "
                        "Its log line: " + line.strip() + " - the lines above it name the GPU and the error; please "
                        "report it at github.com/mw00/project-maya/issues.")
        rc = getattr(getattr(self, "proc", None), "returncode", None)
        if rc in (-2, -15):   # (#539: read as a lack of RAM)
            return ("A signal from outside ended it (SIGINT or SIGTERM: Ctrl+C, kill, a service manager), not a lack "
                    "of RAM.")
        if rc == -6:   # (#1007: SIGABRT is a check that failed - Linux's out-of-memory killer sends SIGKILL, -9)
            hit = next((ln.strip() for ln in reversed(tail.splitlines())
                        if any(k in ln for k in ("Assertion", "terminate called", "what():", "GGML_ASSERT"))), "")
            return ("The engine aborted (SIGABRT): a check inside it or inside a library it calls (the GPU's runtime) "
                    "failed - not a lack of RAM; a fresh engine starts with the next request. "
                    + (f"Its log line: {hit[:600]} - please" if hit else "The lines above in its log name it; please")
                    + " report it at github.com/mw00/project-maya/issues.")
        if rc in (-11, 3221225477, -1073741819):   # (#1533: SIGSEGV, Windows' 0xC0000005 - definitive crash beats earlier log lines)
            kind = "a segmentation fault (SIGSEGV)" if rc == -11 else "an access violation (0xC0000005)"
            hit = next((ln.strip() for ln in reversed(tail.splitlines()) if ln.strip()), "")
            return (f"The engine crashed with {kind} - a bug, not a lack of RAM; a fresh engine starts with the "
                    "next request. " + (f"Its last log line: {hit[:600]} - please" if hit else "Please")
                    + " report it at github.com/mw00/project-maya/issues with its log, the model, the settings and "
                    "maya-report.txt.")
        if rc == 1:   # (#1306: terminal engine diagnostic takes priority over any earlier warning)
            hit = next((ln.strip() for ln in reversed(tail.splitlines()) if ln.strip()), "")
            if re.match(r"maya-[\w.-]+: \S", hit):
                if gpu_oom_line(hit):
                    return ("The engine ran out of GPU VRAM (not system RAM); a fresh engine starts with the next request. "
                            f"Its log line: {hit[:600]} - raise --vram-reserve-mib / --reserve-mib, close other programs "
                            "using the GPU, or lower --max-context.")
                return ("The engine stopped itself with an error, not for a lack of RAM; a fresh engine starts with "
                        f"the next request. Its log line: {hit[:600]} - please report it at "
                        "github.com/mw00/project-maya/issues.")
        if rc != -9:   # (#1912: explicit GPU VRAM OOM is not a system RAM kill; SIGKILL -9 stays Linux's RAM OOM killer)
            oom = gpu_oom_line(tail)
            if oom:
                return ("The engine ran out of GPU VRAM (not system RAM); a fresh engine starts with the next request. "
                        f"Its log line: {oom[:600]} - raise --vram-reserve-mib / --reserve-mib, close other programs "
                        "using the GPU, or lower --max-context.")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        return not getattr(self, "ended", False) and self.proc.poll() is None

    def _activity(self):
        """(CPU seconds, disk bytes read + written) the engine process has used so far; None without psutil."""
        try:
            import psutil
            p = psutil.Process(self.proc.pid)
            t, io = p.cpu_times(), p.io_counters()
            return t.user + t.system, io.read_bytes + io.write_bytes
        except Exception:  # noqa: BLE001 - no psutil or no access: nothing to decide on
            return None

    def _stall_check(self, heard: float, state: dict) -> str | None:
        """Called while the engine is silent (since `heard`, monotonic): a baseline soon after its last line, and at
        ENGINE_STALL_S of silence the comparison - no CPU, disk or GPU work in all that time: why it is ended."""
        t = time.monotonic()
        age = t - heard
        if "base" not in state:
            state["base"], state["t"], state["next"] = self._activity(), t, ENGINE_STALL_S
            return None
        if state["base"] is None or age < state["next"]:
            return None
        now = self._activity()
        try:
            gpu = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu = False
        if now is not None and not gpu and engine_frozen(state["base"], now, t - state["t"]):
            return (f"the engine said nothing for {age:.0f} s and used no CPU, disk or GPU in that time, so it was stuck "
                    "and has been ended (MAYA_ENGINE_STALL_S sets this, 0 = off)")
        state["base"], state["t"], state["next"] = now, t, age + ENGINE_STALL_S   # working: look again a window later
        return None

    def _end(self, why: str):
        """End a stuck engine now; the next request starts it again (Service.run)."""
        print(f"[maya] {why}", flush=True)
        self.ended = True
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def exit_code(self):
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def restart(self):
        """Start the engine again (the same command) after it died; the new process has its own line queue."""
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if getattr(self, "helper_relay", None) is not None:
            self.helper_relay.drain()
        wait_gpu_release(self.proc.pid)
        with self._routes_lock:                         # requests still waiting on the dead one: it is gone
            for q in self._routes.values():
                q.put(None)
        info = dict(self.info)
        # The rid counter and the routes go on across the start: __init__ makes a new counter (from 1) and a new
        # table, and a request that comes in while the old ones are still unwinding would then be given the number of
        # one of them - its lines went to THAT request's queue, the request whose number it took popped its entry, and
        # it waited for its own lines for ever, holding its place in the FIFO (four of those under --parallel and no
        # request starts any more, the queue filling with requests nothing ever takes: the engine restart was the
        # trigger, the silent wait the bug).
        rids, routes, routes_lock = self._rids, self._routes, self._routes_lock
        ctx = self.max_context
        self.ended, self.end_reason = False, ""
        try:
            self.__init__(*self.spawn)
        except Exception:
            # (#351: a start that fails - a GPU that fell off the bus - left max_context 0, so every later request
            #  failed its size check with "exceeds the context (0)" before ensure_engine could try again; the context
            #  stays what it was, the next request starts it again or says why it cannot)
            self.max_context = ctx
            self.info = {**info, **self.info}
            self._rids, self._routes, self._routes_lock = rids, routes, routes_lock
            raise
        self._rids, self._routes, self._routes_lock = rids, routes, routes_lock
        self.info = {**info, **self.info}

    @property
    def last(self) -> dict:
        """The last DONE's figures.  With several conversations at once (multi), the figures of the request this thread
        runs (#310): requests decoded together finish within a step of each other, and one shared field let a request
        report another's timings and cached tokens.  Each request thread has its own (an empty one until its DONE)."""
        if self.multi:
            t = self._tls
            if not hasattr(t, "last"):
                t.last = {}
            return t.last
        return self._last

    @last.setter
    def last(self, v: dict):
        if self.multi:
            self._tls.last = v
        else:
            self._last = v

    def own_progress(self):
        """The prompt progress of the request this thread runs, (read, total, reuse, ms) or None: with several
        conversations at once (multi), from its own PP lines.  `progress` is the engine's latest of any request (the
        Monitor's), and a heartbeat that read it put another conversation's read in this request's prompt_progress: a
        request waiting behind a 600K read reported that read as its own, and its own count once the other ended."""
        if self.multi:
            return getattr(self._tls, "progress", None)
        return self.progress

    def own_prefill_tok_s(self):
        """This thread's prompt-read rate (tokens/s) from its own PP lines, or None."""
        if self.multi:
            return getattr(self._tls, "prefill_tok_s_mean", None)
        return self.prefill_tok_s_mean

    def _parse_done(self, line):
        f = line.split()
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate fields
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        dp = self.dp                                    # the drafts' split (DP just before this DONE; issue #590)
        if dp:
            self.last.update(dp)
            self.dp = None

    @property
    def dp(self) -> dict | None:
        """The DP line's split draft counters, waiting for the DONE that follows it (per request thread in multi)."""
        if self.multi:
            return getattr(self._tls, "dp", None)
        return getattr(self, "_dp", None)

    @dp.setter
    def dp(self, v):
        if self.multi:
            self._tls.dp = v
        else:
            self._dp = v

    def _parse_dp(self, line):
        """DP [rid] kept=N offered=N ds_kept=N ds_offered=N lk_kept=N lk_offered=N rounds=N [pos=1:k/r,...]
        (maya-ds4: the request's drafts by source - DSpark's and the prompt lookup's, issue #590; the DONE's
        drafts_accepted/drafts_offered are their sum, as before)."""
        names = {"kept": "drafts_accepted", "offered": "drafts_offered", "ds_kept": "dspark_accepted",
                 "ds_offered": "dspark_offered", "lk_kept": "lookup_accepted", "lk_offered": "lookup_offered",
                 "rounds": "lookup_rounds"}
        st = {}
        for kv in line.split()[1:]:
            k, _, v = kv.partition("=")
            if k in names:
                try:
                    st[names[k]] = int(v)
                except ValueError:
                    pass
            elif k == "pos":
                try:
                    st["draft_positions"] = [[int(x) for x in p.split(":")[1].split("/")]
                                             for p in v.split(",") if ":" in p]
                except (ValueError, IndexError):
                    pass
        self.dp = st

    def _asked_end(self) -> int:
        """How many times the server told the engine to cut whatever runs (STOP for all, QUIT, WRAP): a request
        compares it with its own start's (_ended_itself)."""
        return self.__dict__.get("_ends", 0)

    def _ask_end(self):
        self.__dict__["_ends"] = self._asked_end() + 1

    def _ended_itself(self, cancel, ends0: int, rid=None) -> None:
        """A DONE read as the request's own end that says "cancel" while nothing asked for it - no STOP or PAUSE
        for this request, no cut for all, no cancel - is the engine's own stop on an error (maya-ds4: a decode step
        or a sample that failed, a GPU's fault; the reason goes to the engine's log).  It used to be reported as
        "length" (#827); it raises EngineFault, which every API reports as its error - with the END line's reason
        (the failed call, the position) when the engine gave one."""
        if (self.last or {}).get("finish") != "cancel" or cancel.is_set() or self._asked_end() != ends0 or \
                rid in self.__dict__.get("_paused", ()):
            return
        gone = bool(getattr(self, "ended", False))       # (its END line: a GPU's state is unknown, it ends now)
        why = (getattr(self, "end_reason", "") or "") if gone else ""   # (the END line's reason, #827)
        log = getattr(self, "log_path", None)
        raise EngineFault(f"the engine stopped this answer itself because of an error after "
                          f"{self.last.get('generated', 0)} tokens (not the token limit)"
                          + (": a GPU's state is unknown after it" if gone else "")
                          + (f" - {why}" if why else "")
                          + ((f"; more in the engine's log ({log})" if why else
                              f"; the reason is in the engine's log ({log})") if log else ""), restarts=gone)

    def _parse_stat(self, line):
        """STAT key=value ... (the GLM engine, every few tokens): live expert-tier counters for the Monitor."""
        st = {}
        for kv in line.split()[1:]:
            k, _, v = kv.partition("=")
            try:
                st[k] = float(v)
            except ValueError:
                st[k] = v
        st["time"] = time.time()
        self.stat = st
        hist = getattr(self, "stat_history", None)
        if hist is None:
            hist = self.stat_history = collections.deque(maxlen=120)
        hist.append(st)

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        keys = ""
        t = sampling.get("temperature")
        tb, te = sampling.get("_think_budget"), sampling.get("_think_end")   # the run config's (StrataService.run)
        think = f" think_budget={tb} think_end={te}" if isinstance(tb, int) and isinstance(te, int) and tb > 0 and \
            te >= 0 else ""
        topen = sampling.get("_think_open")   # (NemoChonk: model emits [THINK] itself; count from there)
        if think and isinstance(topen, int) and not isinstance(topen, bool) and topen >= 0:
            think += f" think_open={topen}"
        also = sampling.get("_think_end_also")   # (Qwen4: <tool_call> ends the reasoning too, PROTOCOL.md 6.2)
        if think and isinstance(also, int) and not isinstance(also, bool) and also >= 0:
            think += f" think_end_also={also}"
        ink = sampling.get("_think_ink")      # (Inkling 2: its segment's close, ik2's GEN think_*)
        if isinstance(ink, dict):
            think = (f" think_open={ink['open']} think_end={ink['end']} think_soft={ink['soft']} think_hard={ink['hard']}"
                     f" think_after=" + ";".join(",".join(str(int(i)) for i in q) for q in ink["after"]) +
                     (ink.get("stops") or ""))
        soft, stops = sampling.get("_think_soft"), sampling.get("_think_stops")
        if think and isinstance(soft, int) and soft > 0 and isinstance(stops, str) and stops:
            think += f" think_soft={soft}{stops}"   # (#746: the engine closes at the sentence's end, a prefix of the state)
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune, tune_keys = sampling.get("strata_tune"), ""
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p", "spec_cum"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    tune_keys += f" {k}={float(v)!r}"
            sd = tune.get("suffix_draft")   # the DeepSeek engine's prompt lookup beside DSpark: off (0) / on (1)
            if isinstance(sd, int) and not isinstance(sd, bool) and sd in (0, 1):
                tune_keys += f" suffix_draft={sd}"
            lt = tune.get("lookup_trust")   # ... (DeepSeek, MiniMax) its trusted rounds without a draft: off / on
            if isinstance(lt, int) and not isinstance(lt, bool) and lt in (0, 1):
                tune_keys += f" lookup_trust={lt}"
            ct = tune.get("cpu_threads")   # the GLM engine's CPU lane threads (more: MAYA_GLM_CPU_LANE_MAX)
            if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
                tune_keys += f" cpu_threads={ct}"
            rc = tune.get("read_chunks")   # ... and the pieces it reads an expert from the SSD in (x3)
            if isinstance(rc, int) and not isinstance(rc, bool) and 1 <= rc <= 16:
                tune_keys += f" read_chunks={rc}"
            mw = tune.get("miss_skip_w")   # the GLM engine's light-miss bar (MAYA_GLM_MISS_SKIP_W) for this request
            if isinstance(mw, (int, float)) and not isinstance(mw, bool) and 0.0 <= float(mw) <= 1.0:
                tune_keys += f" miss_skip_w={float(mw)!r}"
            mf = tune.get("miss_skip_from")   # ... and its first layer (MAYA_GLM_MISS_SKIP_FROM)
            if isinstance(mf, int) and not isinstance(mf, bool) and 0 <= mf <= 1000:
                tune_keys += f" miss_skip_from={mf}"
            sw = tune.get("spec")   # the GLM engine's DFlash decode: its verify window (the anchor and drafts), 2..16;
            if isinstance(sw, int) and not isinstance(sw, bool) and 1 <= sw <= 16:   # 1: no drafting (the token loop)
                tune_keys += f" spec={sw}"
            sn = tune.get("spec_n_min")   # ... drafts it keeps whatever their confidence
            if isinstance(sn, int) and not isinstance(sn, bool) and 0 <= sn <= 15:
                tune_keys += f" spec_n_min={sn}"
            tune_keys += glm_dsa_tune.engine_keys(tune)   # GLM-5.3's engine knobs (nothing without them)
        bias = sampling.get("logit_bias")      # {id: bias}, checked by the handler (logit_bias_of)
        bias_key = (" logit_bias=" + ",".join(f"{int(i)}:{float(b):g}" for i, b in sorted(bias.items()))
                    if isinstance(bias, dict) and bias else "")
        starts = sampling.get("_starts")      # (Service.prepare: the answer opens with one of these)
        if starts:
            bias_key += " starts=" + ";".join(",".join(str(int(i)) for i in q) for q in starts)
        penalty_keys = StrataEngine.penalty_keys(sampling)
        if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) <= 0.0:
            # temperature 0 is greedy: the engine reads temperature=0 as that whatever else the line says, and no other
            # sampler key goes (with only a config's top_p the engine took its sampled path: not deterministic) - but
            # the penalties do: they change the logits greedy picks from (#273: a greedy answer's loops)
            return (" temperature=0" + penalty_keys + think + tune_keys + StrataEngine.projection_key(sampling) +
                    bias_key + StrataEngine.restore_keys(sampling) + StrataEngine.logprob_key(sampling))
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            # the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        keys += penalty_keys
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        keys += think + tune_keys
        return (keys + StrataEngine.projection_key(sampling) + bias_key + StrataEngine.restore_keys(sampling) +
                StrataEngine.logprob_key(sampling))

    @staticmethod
    def penalty_keys(sampling: dict) -> str:
        """The repetition / frequency / presence penalties (llama.cpp's repeat_penalty and repeat_last_n are read as
        repetition_penalty and penalty_last_n): only the ones that change something, and their window with them.  ""
        when none does - the GEN line is then the one it was without them.  The window as llama.cpp's: none given = the
        last 64 tokens, 0 = no penalties, -1 = the whole context - the engines count at most PENALTY_WINDOW_MAX."""
        keys = ""
        pln = sampling.get("penalty_last_n")
        if isinstance(pln, int) and not isinstance(pln, bool) and pln == 0:
            return keys
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            elif pln == -1 and not isinstance(pln, bool):
                keys += f" penalty_last_n={PENALTY_WINDOW_MAX}"
            else:
                keys += " penalty_last_n=64"
        return keys

    @staticmethod
    def restore_keys(sampling: dict) -> str:
        """`marks=<pos>,...`, `tail=<pos>` and `shared=<pos>`: the DeepSeek engine's restore points for this prompt
        (Service.run puts them in `_restore` with MAYA_DS4_RESTORE_POINTS; no other engine gets them).  "" without: the
        line as before."""
        pts = sampling.get("_restore")
        if not isinstance(pts, dict):
            return ""

        def pos(v):
            return isinstance(v, int) and not isinstance(v, bool) and v > 0
        marks = [p for p in pts.get("marks") or () if pos(p)]
        tail, shared = pts.get("tail"), pts.get("shared")
        return ((" marks=" + ",".join(str(p) for p in marks) if marks else "") +
                (f" tail={tail}" if pos(tail) else "") + (f" shared={shared}" if pos(shared) else ""))

    @staticmethod
    def logprob_key(sampling: dict) -> str:
        """`logprobs=<n>`: an LP line after each of the request's T lines, n alternatives in each (OpenAI's logprobs /
        top_logprobs, checked by the handler: logprobs_of).  "" when the request does not ask: the line as before."""
        n = logprobs_asked(sampling)
        return f" logprobs={n}" if n is not None else ""

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the experimental-speed-projection control vector for this request, when the engine was
        started with one (--control-vector-scaled; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("experimental_speed_projection")
        return (f" cvec={int(on)}" if isinstance(on, bool) else "") + StrataEngine.ablate_key(sampling)

    @staticmethod
    def ablate_key(sampling: dict) -> str:
        """`ablate=1`: this request projects the model's refusal direction out (the request's `ablate`, else the
        Models page's default for the model, else the Chat's; the engine loaded the direction with --ablate-default off,
        so a line without the key is the line - and the answer - as before).  An engine without a direction ignores it."""
        return " ablate=1" if sampling.get("ablate") is True else ""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
        if self.multi:
            yield from self._generate_multi(ids, max_new, sampling, cancel, embeddings)
            return
        ends0 = self._asked_end()                         # (_ended_itself: what the server asked of the engine)
        self.__dict__.setdefault("_paused", set()).discard(None)
        self.progress = None
        self.prefill_tok_s_mean = None
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        head = f"GENI {int(max_new)}{self.sampling_keys(sampling or {})} {embeddings}" if embeddings else \
            f"GEN {int(max_new)}{self.sampling_keys(sampling or {})}"
        try:
            turn_mark("gen_start")
            if prompt_memo_on():
                self.proc.stdin.write(f"{head} {join_ids_memo(self.__dict__.setdefault('_join_memo', {}), ids)}\n")
            else:
                self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
            turn_mark("gen_written")
            self.proc.stdin.flush()
            turn_mark("gen_flushed")
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        done = False
        heard, stall = time.monotonic(), {}               # the last line's time; the stall watchdog's samples
        # logprobs: a token is held until its LP line, which the engine writes right after its T line (an engine that
        # writes none for it: the token goes on at the next other line, without them)
        want_lp, lp_wait = logprobs_asked(sampling) is not None, None
        try:
            while True:
                try:
                    line = self.lines.get(timeout=10)
                except queue.Empty:
                    if lp_wait is not None:
                        t, lp_wait = lp_wait, None
                        yield t
                    if cancel.is_set():
                        return
                    if ENGINE_STALL_S > 0:
                        why = self._stall_check(heard, stall)
                        if why:
                            done = True                   # no STOP and no drain: nothing is listening
                            self._end(why)
                            raise EngineDied(why)
                    yield None
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()
                stall.clear()
                if lp_wait is not None and not line.startswith("LP "):
                    t, lp_wait = lp_wait, None
                    yield t
                if line.startswith("T "):
                    if cancel.is_set():
                        return
                    if TURN_TRACE and "gen_start" in TURN and "first_t" not in TURN:
                        turn_mark("first_t")
                        turn_print(len(ids))
                    if want_lp:
                        lp_wait = LpToken(engine_token(line[2:]))
                    else:
                        yield engine_token(line[2:])
                elif line.startswith("LP "):
                    if lp_wait is not None:
                        t, lp_wait = lp_attach(lp_wait, line.split()[1:]), None
                        yield t
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        # (read, total, reuse, ms): prompt progress, one per chunk: also a heartbeat (the
                        # lines reset the 10 s wait, so without this a long prompt would send no keep-alives at all).
                        # `reuse` (engines that print the field): what the conversation cache already held,
                        # `ms` the prompt read's own clock - both go to the stream's prompt_progress
                        self.progress = (int(f[1]), int(f[2]),
                                         int(f[5]) if len(f) >= 6 and f[5].isdigit() else 0,
                                         float(f[3]) if len(f) >= 4 else 0.0)
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                    if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("STAT "):
                    self._parse_stat(line)
                elif line.startswith("NOTE "):                # what happens to the kept conversations
                    print("[maya] " + line[5:].strip(), flush=True)
                    if line.startswith("NOTE reuse-check "):  # (MAYA_REUSE_CHECK: this request's own)
                        self._reuse_note(line, (sampling or {}).get("_turns"))
                elif line.startswith("DP "):                 # the drafts' split, right before this request's DONE
                    self._parse_dp(line)
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    self._ended_itself(cancel, ends0)
                    return
                elif line.startswith("ERR"):
                    done = True
                    self._done_after_err()        # (maya-ds4 / maya-mm3 end the request with a DONE after it)
                    raise self.engine_error(line[4:].strip())
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                if self.can_stop:
                    try:
                        self.proc.stdin.write("STOP\n")
                        self.proc.stdin.flush()
                    except OSError:
                        pass
                # Not bounded like the multi one: one conversation shares one line queue, so going on before this
                # request's DONE handed its lines (T ... DONE) to the next request, and every request after it read
                # the one before's answer (a request cancelled 70 s into a long prompt: the engine looks
                # at STOP between the prompt's chunks, and a 32K chunk deep in a long context takes over a minute).
                # The engine is busy with it either way, so the drain waits; only a stuck engine (the stall watchdog,
                # MAYA_ENGINE_STALL_S) ends it.  DRAIN_S is when it says so.
                t0 = heard = time.monotonic()
                said, stall = False, {}
                while True:
                    try:
                        line, quiet = self.lines.get(timeout=5), False
                    except queue.Empty:
                        line, quiet = None, True
                    # (looked at on every line too: a prompt's progress lines go on while its chunk is read)
                    if not said and time.monotonic() - t0 >= DRAIN_S:
                        said = True
                        print(f"[maya] stopped, and the engine has not said the request ended after {DRAIN_S:.0f} s "
                              "(MAYA_DRAIN_S) - it is still working on it (a long prompt is stopped between its "
                              "chunks); waiting for it", flush=True)
                    if quiet:
                        why = self._stall_check(heard, stall) if ENGINE_STALL_S > 0 else None
                        if why:
                            self._end(why)
                            break
                        continue
                    heard = time.monotonic()
                    stall.clear()
                    if line is None:
                        self.lines.put(None)                # (the engine is gone: the next reader hears it too)
                        break
                    if line.startswith("STAT "):
                        self._parse_stat(line)   # the final snapshot can follow EOS or the consumer's last token
                        continue
                    if line.startswith("ERR"):
                        self._done_after_err()
                        break
                    if line.startswith("DP "):
                        self._parse_dp(line)
                        continue
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        if said:
                            print(f"[maya] the stopped request ended after {heard - t0:.0f} s", flush=True)
                        break

    # How long, after an ERR, the reader waits for the DONE that may follow it: maya-ds4 and maya-mm3 print one right
    # after (in the same flush), the GLM engine none for most errors - so a short wait, not DRAIN_S.
    ERR_DONE_S = 0.5

    def _done_after_err(self):
        """After an ERR (single stream): take the DONE the engine may print after it, so the next request does not read
        that stale DONE as its own end (it returned an empty answer).  STAT / NOTE lines meanwhile are handled; the
        wait ends at another line, at the engine's end or after ERR_DONE_S."""
        end = time.monotonic() + self.ERR_DONE_S
        while True:
            try:
                line = self.lines.get(timeout=max(0.01, end - time.monotonic()))
            except queue.Empty:
                return
            if line is None:
                self.lines.put(None)
                return
            if line.startswith("DONE"):
                return
            if line.startswith("STAT "):
                self._parse_stat(line)
            elif line.startswith("NOTE "):
                print("[maya] " + line[5:].strip(), flush=True)
            else:
                return                                  # (not this request's end: dropped, as before)

    def command(self, line: str, expect: str, timeout: float = 60.0) -> str:
        """One control line between requests (the GLM engine's VLEND / VRECLAIM) -> its answer line; ValueError on
        the engine's ERR or no answer.  The caller holds the service's FIFO, so no request is reading the lines."""
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except OSError:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        end = time.time() + timeout
        while True:
            try:
                got = self.lines.get(timeout=max(0.1, end - time.time()))
            except queue.Empty:
                raise ValueError(f"the engine did not answer {line.split()[0]}") from None
            if got is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            if got.startswith(expect):
                return got.strip()
            if got.startswith("ERR"):
                raise self.engine_error(got[4:].strip())

    def wrap(self):
        """The server is stopping: a request still thinking closes its reasoning at the next token and answers."""
        self._ask_end()
        try:
            self.proc.stdin.write("WRAP\n")
            self.proc.stdin.flush()
        except OSError:
            pass

    def _generate_multi(self, ids, max_new, sampling, cancel, embeddings=None):
        """generate() on an engine that runs several conversations: this request's GEN carries rid=<id>, its lines come
        back through its own queue (_route), and STOP <id> ends it alone."""
        rid = next(self._rids)
        ends0 = self._asked_end()                         # (_ended_itself: what the server asked of the engine)
        q: queue.Queue = queue.Queue()
        turns = (sampling or {}).get("_turns")             # (MAYA_REUSE_CHECK: _route reads its reuse-check line)
        if turns is not None:
            self.__dict__.setdefault("_reuse_turns", {})[rid] = turns
        with self._routes_lock:
            self._routes[rid] = q
        self._tls.rid = rid
        self._tls.progress = None                       # (own_progress: this request's, from its own PP lines)
        self._tls.prefill_tok_s_mean = None             # (own_prefill_tok_s: this request's, from its own PP lines)
        self.progress = None
        self.prefill_tok_s_mean = None
        keys = self.sampling_keys(sampling or {}) + f" rid={rid}"
        slot = (sampling or {}).get("id_slot")           # llama.cpp's id_slot: this conversation only (GEN slot=<n>)
        if isinstance(slot, int) and not isinstance(slot, bool) and slot >= 0:
            keys += f" slot={slot}"
        head = f"GENI {int(max_new)}{keys} {embeddings}" if embeddings else f"GEN {int(max_new)}{keys}"
        done = False
        try:
            try:
                self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
                self.proc.stdin.flush()
            except OSError:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
            heard, stall = time.monotonic(), {}
            # how long a wait before the checks (the engine-wide stall watchdog, this request's own quiet): 10 s, or
            # less when MAYA_REQUEST_QUIET_S is set low (so a test - or a tuned server - sees it in its own time)
            poll_s = 10.0 if REQUEST_QUIET_S <= 0 else min(10.0, max(0.2, REQUEST_QUIET_S / 2))
            want_lp, lp_wait = logprobs_asked(sampling) is not None, None   # (as generate(): a token waits for its LP)
            # the wait goes in short steps, so a client gone away (cancel) sends this request's STOP at once: a long
            # one-piece prompt read writes no line of it until it ends, and the STOP then waited for poll_s - while
            # the next request (often the same conversation sent again) was placed beside the stopped one, in another
            # conversation, and read its prompt from the shared start (#1057).  The checks below keep poll_s.
            step, waited_from = min(poll_s, CANCEL_POLL_S), time.monotonic()
            while True:
                try:
                    line = q.get(timeout=step)
                except queue.Empty:
                    if time.monotonic() - waited_from < poll_s and not cancel.is_set():
                        continue
                    waited_from = time.monotonic()
                    if lp_wait is not None:
                        t, lp_wait = lp_wait, None
                        yield t
                    if cancel.is_set():
                        return
                    if ENGINE_STALL_S > 0:
                        why = self._stall_check(heard, stall)
                        if why:
                            done = True
                            self._end(why)
                            raise EngineDied(why)
                    quiet = time.monotonic() - heard
                    if REQUEST_QUIET_S > 0 and quiet >= REQUEST_QUIET_S:
                        # The engine is alive (the other requests' lines reach them), so silence for this rid is this
                        # request's loss: end it here rather than hold the FIFO place for a line that is not coming.
                        print(f"[maya] request {rid}: the engine has said nothing of it for {quiet:.0f} s - stopping it "
                              f"and giving its place in the queue back (MAYA_REQUEST_QUIET_S={REQUEST_QUIET_S:.0f})",
                              flush=True)
                        try:
                            self.proc.stdin.write(f"STOP {rid}\n")
                            self.proc.stdin.flush()
                        except OSError:
                            pass
                        done = True                        # nothing of its own to drain: later lines are dropped
                        raise ValueError(f"the engine never answered this request ({quiet:.0f} s without a line of "
                                         "its own); it was stopped")
                    yield None
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = waited_from = time.monotonic()
                stall.clear()
                f = line.split()
                if lp_wait is not None and not line.startswith("LP "):
                    t, lp_wait = lp_wait, None
                    yield t
                if line.startswith("T "):
                    if cancel.is_set():
                        return
                    if want_lp:
                        lp_wait = LpToken(engine_token(f[2]))
                    else:
                        yield engine_token(f[2])
                elif line.startswith("LP "):
                    if lp_wait is not None:
                        t, lp_wait = lp_attach(lp_wait, f[2:]), None
                        yield t
                elif line.startswith("PP "):
                    if len(f) >= 4 and f[2].isdigit() and f[3].isdigit():
                        self.progress = self._tls.progress = (int(f[2]), int(f[3]),
                                                              int(f[6]) if len(f) >= 7 and f[6].isdigit() else 0,
                                                              float(f[4]) if len(f) >= 5 else 0.0)
                        self.prefill_tok_s_mean = self._tls.prefill_tok_s_mean = float(f[5]) if len(f) >= 6 else None
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("DP "):
                    self._parse_dp("DP " + line.split(None, 2)[2])
                elif line.startswith("DONE "):
                    self._parse_done("DONE " + line.split(None, 2)[2])
                    done = True
                    self._ended_itself(cancel, ends0, rid)
                    return
                elif line.startswith("ERR "):
                    done = True
                    raise self.engine_error(line.split(None, 2)[2].strip() if len(f) > 2 else "engine error")
        finally:
            if not done:                                  # the consumer stopped early: stop this request, drain it
                try:
                    self.proc.stdin.write(f"STOP {rid}\n")
                    self.proc.stdin.flush()
                except OSError:
                    pass
                # The drain is bounded: an engine that does not honour the STOP (or whose DONE for this rid was
                # already dropped) left this loop waiting for a line that never came, holding the request's place in
                # the FIFO for ever.  Past DRAIN_S: say so, drop the route, and let the next request run.
                end = time.monotonic() + DRAIN_S
                while True:
                    try:
                        line = q.get(timeout=max(0.05, end - time.monotonic()))
                    except queue.Empty:
                        print(f"[maya] request {rid}: stopped, and the engine did not say it had ended within "
                              f"{DRAIN_S:.0f} s (MAYA_DRAIN_S) - going on; the engine may still be writing it",
                              flush=True)
                        break
                    if line is None or line.startswith("ERR "):
                        break
                    if line.startswith("DP "):
                        self._parse_dp("DP " + line.split(None, 2)[2])
                        continue
                    if line.startswith("DONE "):
                        self._parse_done("DONE " + line.split(None, 2)[2])
                        break
            with self._routes_lock:
                if self._routes.get(rid) is q:                # (a restarted engine's table may hold another one)
                    del self._routes[rid]
            self.__dict__.get("_paused", set()).discard(rid)
            self.__dict__.get("_reuse_turns", {}).pop(rid, None)
            self._tls.rid = None

    def pause(self, keep: bool = False):
        """End the request in flight at its next step and keep the conversation's state with what it wrote (the
        fair slices: prompt + written tokens then continues with one token to read).  The tokens it still writes
        before its DONE come as usual.  keep (a request's first slice): the engine first sets its prompt's state
        aside for the chat's next turn, whose history does not repeat the answer as written (no reasoning)."""
        rid = getattr(getattr(self, "_tls", None), "rid", None) if self.multi else None
        self.__dict__.setdefault("_paused", set()).add(rid)   # (its DONE's "cancel" is this, not an error)
        if rid is None and self.multi:
            self._ask_end()
        try:
            if rid is not None:
                self.proc.stdin.write(f"PAUSE {rid}{' keep' if keep else ''}\n")
            else:
                self.proc.stdin.write("PAUSE keep\n" if keep else "PAUSE\n")
            self.proc.stdin.flush()
        except OSError:
            pass

    def cut(self):
        """End the request in flight at its next step (its answer is cut there)."""
        self._ask_end()
        if self.can_stop:
            try:
                self.proc.stdin.write("STOP\n")
                self.proc.stdin.flush()
            except OSError:
                pass

    def close(self):
        """QUIT, then wait for the engine to end: with kept conversations (MAYA_GLM_SLOT_KEEP) it first writes the
        one it holds, so it gets MAYA_ENGINE_QUIT_S seconds (50; llama-swap's unloadTimeout should exceed it)."""
        wait = float(os.environ.get("MAYA_ENGINE_QUIT_S", "50") or 50)
        self._ask_end()
        if getattr(self, "helper_relay", None) is not None:
            self.helper_relay.drain()
        try:
            if self.can_stop:                           # a request in flight ends at its next step first: QUIT
                self.proc.stdin.write("STOP\n")         # alone lets it run to max_tokens before the engine ends
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            end = time.monotonic() + wait
            src = getattr(self, "lines", None)          # after start-up the pump thread owns stdout: read its queue
            while self.proc.poll() is None and time.monotonic() < end:
                if src is not None:
                    try:
                        line = src.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
                    except queue.Empty:
                        continue
                else:
                    line = self.proc.stdout.readline()
                if not line:
                    break
                if line.startswith("NOTE "):
                    print("[maya] " + line[5:].strip(), flush=True)
            self.proc.wait(timeout=max(0.1, end - time.monotonic()))
        except Exception:
            print(f"[maya] the engine did not end within {wait:.0f} s: stopped", flush=True)
            self.proc.kill()
        finally:
            if getattr(self, "helper_relay", None) is not None:
                self.helper_relay.drain()


PICTURE_DIR_PREFIXES = ("maya-vision-", "maya-ds4-pictures-", "maya-hy4-pictures-", "maya-mm3-pictures-",
                        "maya-qwen4moe-pictures-")
PICTURE_DIR_PID = ".maya-pid"       # the server that owns the folder (a second server running at once keeps its own)


def picture_dir(prefix: str) -> Path:
    """A folder in the temp directory for the pictures a server reads (cached by hash while it runs).  It goes when the
    server ends (any way out of main(); #1180) - on tmpfs these folders were RAM that was never given back."""
    d = Path(tempfile.mkdtemp(prefix=prefix))
    with contextlib.suppress(OSError):
        (d / PICTURE_DIR_PID).write_text(str(os.getpid()), encoding="ascii")
    atexit.register(shutil.rmtree, str(d), True)
    return d


def clean_stale_picture_dirs(older_than: float = 86400.0, temp: str | None = None, now: float | None = None) -> int:
    """At start: the picture folders of earlier runs that ended without removing theirs (kill -9, a power cut): only
    ours (the prefixes above), only in the temp directory, only when older than a day and their server is gone.  The
    number removed."""
    root = Path(temp or tempfile.gettempdir())
    now = time.time() if now is None else now
    n = 0
    try:
        entries = list(root.iterdir())
    except OSError:
        return 0
    for d in entries:
        try:
            if not d.name.startswith(PICTURE_DIR_PREFIXES) or d.is_symlink() or not d.is_dir():
                continue
            if now - d.stat().st_mtime < older_than:
                continue
            try:
                pid = int((d / PICTURE_DIR_PID).read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                pid = 0
            if pid and pid != os.getpid():
                try:
                    import psutil
                    if psutil.pid_exists(pid):
                        continue                         # (its server still runs)
                except ImportError:
                    pass
            shutil.rmtree(d, ignore_errors=True)
            n += not d.exists()
        except OSError:
            continue
    return n


class Vision:
    """The resident image encoder: `maya-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    and `VID <video> <out>` lines and writes each picture's embeddings (a video: one record per frame); results
    are cached by the source's hash, so a conversation that sends the same picture again (every turn, with most
    clients) encodes it once.

    On demand (start=False, `lend`/`reclaim` set - the GLM engine's VLEND / VRECLAIM): no process until a picture
    needs encoding; the engine first empties the tail of its expert cache on the first GPU and frees it, the encoder
    starts in that memory, and once the request's pictures are encoded (`active()`) it ends and the engine takes the
    memory back.  The decode keeps the whole cache between pictures (~18% faster on Mercury than with the encoder
    resident), for a second or two of start-up per request with new pictures."""

    def __init__(self, cfg: dict, log=None, env: dict | None = None, start: bool = True):
        # (no "model": no text model - Inkling 2's encoder reads its pictures from the mmproj alone)
        args = [cfg["exe"], "--mmproj", cfg["mmproj"]] + (["--model", cfg["model"]] if cfg.get("model") else [])
        gpu = cfg.get("gpu")   # "gpu": <n> means GPU <n>: still --gpu ("gpu": false is a bool, not GPU 0)
        if gpu is True or type(gpu) is int:
            args.append("--gpu")
        else:   # on the CPU with CUDA hidden: no context on a GPU either (as the on-demand CPU start)
            env = dict(env if env is not None else os.environ, CUDA_VISIBLE_DEVICES="")
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        if cfg.get("max_tokens"):
            args += ["--max-tokens", str(cfg["max_tokens"])]
        if cfg.get("no_flash_attn"):   # GLM-5.3's encoder on a GPU: full-precision attention (cosine 0.9997 vs 0.999)
            args.append("--no-flash-attn")
        self.args, self.log, self.env = args, log, env
        self.dir = picture_dir("maya-vision-")
        self.proc = None
        self.lend = self.reclaim = None   # on demand: callables (the engine's VLEND / VRECLAIM), wired by main()
        # on demand without lending (Inkling 2: maya-ik2 lends no memory): a callable, True when the GPU's free memory
        # holds the encoder now - it then starts there, else on the CPU (no GPU visible, `cpu_threads`); ends after
        self.room = None
        self.cpu_threads = 0
        self.on_gpu = None                # (where the last on-demand start ran: True GPU, False CPU)
        self.owed = False                 # the engine's memory is not back yet (a reclaim that kept failing)
        self.lock = threading.RLock()
        self.cache: dict[str, tuple[Path, int]] = {}
        if start:
            try:
                self._start()
            except BaseException:
                shutil.rmtree(self.dir, ignore_errors=True)
                raise

    def _start(self):
        if self.lend is not None:
            self.settle()
            self.lend()
        args, env = self.args, self.env
        if self.room is not None:
            self.on_gpu = bool(self.room())
            print(f"[maya] images: reading the pictures on the {'GPU' if self.on_gpu else 'CPU'}", flush=True)
            if not self.on_gpu:
                args = [x for x in args if x != "--gpu"] + \
                    (["--threads", str(self.cpu_threads)] if self.cpu_threads and "--threads" not in args else [])
                env = dict(env if env is not None else os.environ, CUDA_VISIBLE_DEVICES="")
        try:
            self.proc = runtime_process.popen(args + (["--no-warmup"] if self.lend is not None or self.room is not None
                                                 else []),
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self.log or subprocess.DEVNULL, text=True, encoding="utf-8",
                                         bufsize=1, env=env)
            track_spawned(self.proc)
            line = self.proc.stdout.readline()
            if not line.startswith("READY"):
                raise RuntimeError("the vision encoder did not start: " + line.strip())
        except BaseException:
            try:
                runtime_process.abort(self.proc)
            finally:
                self.proc = None
                self._stop()  # settle borrowed engine memory; keep an on-demand encoder's cache
            raise

    def _stop(self):
        if self.proc is not None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        if self.reclaim is not None:
            self.owed = True
            for _ in range(40):          # the driver frees an ended process's memory within moments
                if self.settle():
                    return
                time.sleep(0.25)
            print("[maya] the vision encoder's GPU memory is not back yet: prompts are read token by token until "
                  "it is", flush=True)

    def settle(self) -> bool:
        """The engine takes back the memory an earlier encode borrowed (true when nothing is owed)."""
        if not self.owed:
            return True
        try:
            self.reclaim()
            self.owed = False
        except ValueError:
            pass
        return not self.owed

    @contextlib.contextmanager
    def active(self):
        """The request's pictures are encoded inside: an on-demand encoder ends at the exit and the engine has its
        memory back before the request runs."""
        with self.lock:
            try:
                yield self
            finally:
                if (self.lend is not None or self.room is not None) and self.proc is not None:
                    self._stop()

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            return base64.b64decode(source.split(",", 1)[1])
        if source.startswith(("http://", "https://")):
            req = urllib.request.Request(source, headers={"User-Agent": "maya"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        path = source[7:] if source.startswith("file://") else source
        if path and os.path.isfile(path):
            return Path(path).read_bytes()
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def normalize(data: bytes) -> bytes:
        """The formats maya-vision's decoder (stb_image) reads pass through; anything else is converted to PNG."""
        if data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def encode(self, source: str) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens)."""
        data = self.normalize(self.load(source))
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if key in self.cache:
                if self.cache[key][0].is_file():
                    return self.cache[key]
                del self.cache[key]
            if self.proc is None:
                self._start()
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            self.proc.stdin.write(f"ENC {img} {out}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.cache[key] = (out, int(line.split()[1]))
            if len(self.cache) > 64:                                   # oldest first
                old = next(iter(self.cache))
                self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    VIDEO_FPS = 4.0                                        # (llama.cpp's mtmd default: the frames a second it reads)

    @staticmethod
    def video_container(data: bytes) -> str | None:
        """The container a video's first bytes name - MP4 / MOV, WebM / MKV or AVI - else None.  Only those reach
        ffmpeg: anything else (a playlist is text) could make it open other files or URLs while it reads."""
        if data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
            return "mp4"
        if data[:4] == b"\x1a\x45\xdf\xa3":
            return "webm"
        if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
            return "avi"
        return None

    @staticmethod
    def video_seconds(path: Path) -> float | None:
        """A video file's duration by ffprobe (files only - no other protocol), None when it does not say."""
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_entries",
                                "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                               capture_output=True, text=True, timeout=30)
            return float(r.stdout.strip().splitlines()[0]) if r.returncode == 0 and r.stdout.strip() else None
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def encode_video(self, source: str) -> tuple[Path, list[int]]:
        """-> (embeddings file, the frames' token counts), one SVE1 record per frame."""
        import shutil
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            raise ValueError("videos need ffmpeg and ffprobe on this PC (Linux: sudo apt install ffmpeg; Windows: winget "
                             "install Gyan.FFmpeg; macOS: brew install ffmpeg), then restart Maya")
        data = self.load(source)
        if self.video_container(data) is None:
            raise ValueError("this video's format is not one Maya reads: send MP4, MOV, WebM, MKV or AVI")
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if key in self.cache:
                if self.cache[key][0].is_file():
                    return self.cache[key]
                del self.cache[key]
            vid, out = self.dir / f"{key}.vid", self.dir / f"{key}.sve"
            vid.write_bytes(data)
            # a long video is many frames (every one an image's tokens): refused before it is decoded
            limit = max(1, int(os.environ.get("MAYA_VIDEO_MAX_FRAMES", "240") or 240))
            seconds = self.video_seconds(vid)
            if seconds is not None and seconds * self.VIDEO_FPS > limit:
                vid.unlink(missing_ok=True)
                raise ValueError(f"the video is {seconds:.0f} s long: {seconds * self.VIDEO_FPS:.0f} frames at "
                                 f"{self.VIDEO_FPS:g} a second, more than the {limit} Maya reads (MAYA_VIDEO_MAX_FRAMES "
                                 f"sets it; every frame takes an image's share of the context)")
            if self.proc is None:
                self._start()
            self.proc.stdin.write(f"VID {vid} {out}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            vid.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the video could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            # the frames' token counts come from the record headers: int32 {magic, n_tokens, nx, ny, n_embd} each
            counts = []
            with open(out, "rb") as f:
                while hdr := f.read(20):
                    magic, n, _, _, n_embd = struct.unpack("<5i", hdr)
                    if magic != 0x31455653 or n_embd <= 0:
                        raise ValueError("not an SVE1 embeddings file")
                    counts.append(n)
                    f.seek(n * n_embd * 4, 1)
            self.cache[key] = (out, counts)
            if len(self.cache) > 64:                                   # oldest first
                old = next(iter(self.cache))
                self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        shutil.rmtree(self.dir, ignore_errors=True)    # (#1180: the pictures it kept go with the server)


def gpu_free_bytes(gpu: int) -> int | None:
    """The free memory of NVIDIA GPU `gpu` (nvidia-smi's numbering) now, or None when nvidia-smi cannot say."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)],
                           capture_output=True, text=True, timeout=20)
        return int(r.stdout.strip().splitlines()[0]) << 20 if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def amd_gpu_free_bytes(gpu: int, sysfs: str | None = None, meminfo: str = "/proc/meminfo") -> int | None:
    """The free memory of AMD GPU `gpu` (HIP's numbering, Linux) now: its VRAM's, as the amdgpu driver says
    (mem_info_vram_total / _used); on an APU whose memory is the RAM (a carve-out under 8 GiB beside a GTT larger than
    it: Strix / Gorgon Halo) what MemAvailable leaves beyond the max(8 GiB, 10% of the RAM) the engines keep free.
    None when it does not read."""
    from serve import telemetry   # (its KFD -> render node numbering, as the Monitor reads the cards)

    def num(path):
        try:
            with open(path, encoding="utf-8") as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            return None
    dev = telemetry.amd_device_dir(gpu, sysfs)
    if not dev:
        return None
    total, used = num(os.path.join(dev, "mem_info_vram_total")), num(os.path.join(dev, "mem_info_vram_used"))
    gtt = num(os.path.join(dev, "mem_info_gtt_total"))
    if total is not None and total < (8 << 30) and gtt is not None and gtt > total:
        try:
            with open(meminfo, encoding="utf-8") as f:
                kb = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in f if ":" in line)
                      if k in ("MemTotal", "MemAvailable")}
            margin = max(8 << 30, kb["MemTotal"] * 1024 // 10)
            return max(0, kb["MemAvailable"] * 1024 - margin)
        except (OSError, ValueError, KeyError):
            return None
    return total - used if total is not None and used is not None else None


def vision_plan(cfg: dict, env: dict, cache_file: Path):
    """(vision config, the encoder's environment, on demand?, footprint, the ENGINE's environment) for a config with
    pictures.  The one place the engine's environment gets its picture-related keys (the GLM engine's lend size; the
    server and the bench both start the engine from it).  maya-ik2 lends no memory and plans none for pictures: its
    start - context, cache, drafter - is the same with pictures on or off; the encoder takes what is free when a
    picture arrives, else the CPU."""
    vcfg = cfg.get("vision") or None
    venv = dict(env)
    # the encoder's GPU: "gpu": true is the engine's first card as before, "gpu": <n> pins it to card n
    # (nvidia-smi's number): on a second card the encoder's ~2 GB come off that card instead of off the
    # expert pool of the model's own card (where VLEND would have to empty its tail for every picture)
    vgpu = vcfg.get("gpu") if vcfg else None
    vdev = vgpu if isinstance(vgpu, int) and not isinstance(vgpu, bool) else None
    if vcfg and (vdev is not None or vgpu) and cfg.get("backend") != "metal":
        vis = vdev if vdev is not None else (gpu_list(cfg) or [None])[0]
        if vis is not None:   # CUDA_DEVICE_ORDER=PCI_BUS_ID in child_env keeps nvidia-smi's numbering
            venv["HIP_VISIBLE_DEVICES" if cfg.get("backend") == "hip" else "CUDA_VISIBLE_DEVICES"] = str(vis)
    # the GLM engine lends the encoder the tail of its expert cache while it encodes, sized by what the encoder
    # measured on this GPU ("resident": true keeps the encoder running beside the model, holding its VRAM)
    # (Metal: one memory shared with the engine, which answers ERR to VLEND / VRECLAIM: the encoder stays resident)
    # (a pinned card: the lending frees the pool on the engine's own card, which the encoder does not run on
    # there, so a pinned encoder is resident; pinned to the engine's first card, it still lends as before)
    on_demand = (bool(vcfg) and (vdev is not None or vgpu) and not vcfg.get("resident")
                 and cfg.get("backend") != "metal"
                 and (vdev is None or vdev == (gpu_list(cfg) or [None])[0]))
    engine_env, fp = env, None
    if on_demand:
        fp = vision_footprint(vcfg, venv, cache_file, (gpu_list(cfg) or [0])[0])
        if fp is None:
            vcfg, on_demand = dict(vcfg, gpu=False), False
        else:
            vcfg = dict(vcfg, max_tokens=fp[0])
            if models.family(cfg) != "ik2":
                engine_env = dict(env, MAYA_GLM_VISION_LEND_MB=str((fp[1] >> 20) + 1))
    return vcfg, venv, bool(on_demand), fp, engine_env


def engine_environment(cfg: dict, cache_file: Path) -> dict:
    """The environment the engine is started with for this config: child_env plus the picture keys."""
    return vision_plan(cfg, child_env(cfg), cache_file)[4]


def vision_footprint(vcfg: dict, env: dict, cache_file: Path, gpu: int) -> tuple[int, int] | None:
    """(image token cap, bytes) for the on-demand vision encoder on THIS machine's first GPU: measured once by
    `maya-vision --measure` (before the model loads, so the GPU is otherwise idle) and cached per encoder file, cap
    and GPU.  A cap the config does not set is the largest of 4096 / 2048 / 1024 image tokens whose footprint stays
    within 15% of the card (a 32 GB card keeps 4096, an 8-12 GB card gets 1024).  None: no GPU to measure on, or
    no measurement (the encoder failed or printed no well-formed MEM line)."""
    try:
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    if not isinstance(cache, dict):                     # a hand-edited or damaged file: measured again
        cache = {}
    st = Path(vcfg["mmproj"]).stat()
    caps = [int(vcfg["max_tokens"])] if vcfg.get("max_tokens") else [4096, 2048, 1024]
    for i, cap in enumerate(caps):
        key = f"{Path(vcfg['mmproj']).resolve()}|{st.st_size}|{int(st.st_mtime)}|gpu{gpu}|cap{cap}|" \
              f"fa{0 if vcfg.get('no_flash_attn') else 1}"
        m = cache.get(key)
        if not isinstance(m, dict) or not all(isinstance(m.get(k), int) and m[k] > 0 for k in ("bytes", "total")):
            m = None
        if m is None:
            args = [vcfg["exe"], "--mmproj", vcfg["mmproj"]] + \
                (["--model", vcfg["model"]] if vcfg.get("model") else []) + \
                ["--gpu", "--max-tokens", str(cap), "--measure"] + (["--no-flash-attn"] if vcfg.get("no_flash_attn") else [])
            print(f"[maya] images: measuring the vision encoder on this GPU ({cap} image tokens) ...", flush=True)
            try:
                r = subprocess.run(args, capture_output=True, text=True, timeout=600, env=env)
                # only a measurement that ran to its end (an encoder whose warm-up failed exits 1 without one)
                f = next((l.split() for l in r.stdout.splitlines() if l.startswith("MEM ")), None) \
                    if r.returncode == 0 else None
            except (OSError, subprocess.TimeoutExpired):
                f = None
            if f is None or len(f) != 4 or not all(x.isdigit() for x in f[1:]) or int(f[3]) == 0:
                return None
            # its weights and work buffers, the context this process had (and whatever else used the card then -
            # the safe side), and 256 MB of slack
            m = cache[key] = {"bytes": int(f[1]) + int(f[2]) + (256 << 20), "total": int(f[3])}
            try:
                cache_file.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            except OSError:
                pass
        if len(caps) == 1 or m["bytes"] <= 0.15 * m["total"] or i == len(caps) - 1:
            return cap, int(m["bytes"])
    return None


trained_context = models.trained_context            # (the context a model was trained for: serve/models.py)


def start_trained_context(svc, cfg: dict) -> threading.Thread | None:
    """Qwen4-35B-A3B's trained context (its GGUF's qwen4exp.context_length, a FITQ file's max_position_embeddings:
    serve/models.py trained_context_of), read in the background into svc.trained_context - the top of the dashboard's
    Context size slider; the config's own --max-context and everything else stay as they are.  None: no model file
    named."""
    args = [str(x) for x in cfg.get("args") or []]
    if not any(f in args[:-1] for f in ("--model", "--gguf", "-m")):
        return None
    t = threading.Thread(target=lambda: setattr(svc, "trained_context", models.trained_context_of(cfg)), daemon=True)
    t.start()
    return t
trained_context_ds4 = models.trained_context_ds4
pack_model_name_ds4 = models.pack_model_name_ds4


def gpu_list(cfg: dict) -> list[int]:
    """The config's "gpu": one card (2), or several for a layer split ([0, 2] or "0,2"), numbered as nvidia-smi
    numbers them; [] when it names none."""
    g = cfg.get("gpu")
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]


def engine_spawn_from_config(cfg, *, env=None, cache_file=None):
    """Shared launch preflight. Never rebuild, calibrate or edit the target on a swap."""
    exe = cfg.get('exe')
    if not exe or not Path(exe).is_file():
        raise ValueError(f'engine missing: {exe}')
    args = cfg.get('args') or []
    target = next((models.flag(args, k) for k in ('--model', '--gguf', '-m', '--pack', '--glm-pack')
                   if k in args[:-1]), None)
    files = [Path(cfg.get('tokenizer') or '.') / 'vocab.json']
    if target or Path(exe).name.startswith('maya-'):
        files.append(target)
    if models.family(cfg) == 'qwen4moe':
        files.extend(models.Q4S.model_files(cfg))
    if '--mmproj' in args:
        files.append(models.flag(args, '--mmproj'))
    for path in files:
        if not path or not Path(path).exists():
            raise ValueError(f'model or tokenizer file missing: {path}')
    if cfg.get('cwd') and not Path(cfg['cwd']).is_dir():
        raise ValueError('engine working directory missing')
    if env is None:
        env = engine_environment(cfg, cache_file or Path('vision-memory.json'))
    return exe, engine_args(cfg), cfg.get('cwd'), cfg.get('log'), env


def engine_args(cfg: dict) -> list[str]:
    """The engine's arguments: the config's, and with several GPUs the layer split across them ("layer_split" in the
    config: "auto" by default, or the first layer of each later GPU's share, e.g. "18" or "16,32")."""
    args = list(cfg["args"])
    # (maya-ik2 on two GPUs splits by experts, not layers - its --gpus 2 is in the config's args)
    gl = gpu_list(cfg)
    if len(gl) > 1 and models.family(cfg) in ("qwen4moe", "nemochonk") and cfg.get("backend") not in ("metal", "intel"):
        # child_env exposes the selected cards via CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES, so the engine sees
        # runtime ordinals 0..N-1.  Remap legacy configs that stored physical card ids (e.g. --gpus 1,2) and add
        # --gpus when absent.
        vis = ",".join(str(i) for i in range(len(gl)))
        if "--gpus" in args:
            idx = args.index("--gpus")
            if idx + 1 < len(args):
                args[idx + 1] = vis
        else:
            args += ["--gpus", vis]
    if len(gl) > 1 and "--layer-split" not in args and models.family(cfg) not in ("ik2", "ling"):
        args += ["--layer-split", str(cfg.get("layer_split") or "auto")]
    # --parallel N: each extra conversation's rings and KV come out of the experts' room, and the prompt path
    # needs its own room there.  On a card the model already fills (Maya-XS leaves ~130 MB) the third
    # conversation leaves nothing and the first prompt fails with "the prompt path's room ... out of memory"
    # (measured on a 20 GB RTX 4000 Ada: 2 conversations 24.5 tok/s aggregate, 3 unusable).
    # MAYA_PAR_MAX caps the conversations asked of the engine before it starts; the requests beyond it wait in
    # this server's own queue instead of starving the others.  MAYA_PAR_MAX=2 on that card, for example.
    # (the config's own env keys are renamed to their older MAYA_ names by env_in on load: both are read)
    _env = cfg.get("env") or {}
    cap = (_env.get("MAYA_PAR_MAX") or _env.get(maya_names.read_as("MAYA_PAR_MAX")) or
           os.environ.get("MAYA_PAR_MAX"))
    if cap and str(cap).strip().isdigit() and int(str(cap).strip()) >= 1:   # (0: no cap, never --parallel 0)
        cap = int(str(cap).strip())
        for i, a in enumerate(args):
            if a == "--parallel" and i + 1 < len(args) and args[i + 1].isdigit() and int(args[i + 1]) > cap:
                print("[maya] --parallel %s capped to %d (MAYA_PAR_MAX): the requests beyond it wait in the "
                      "queue instead of starving the others" % (args[i + 1], cap), flush=True)
                args[i + 1] = str(cap)
    return args


HY4_DRAFT_QS = (   # (--drafting auto's trial: requests as in real use - code, an explanation, plain text)
    "Write a Python script that reads a CSV file of sales (date, region, amount) and prints the total for each region "
    "and month as a table, with comments.",
    "Explain how a hash table works, then show a short Python class that implements one.",
    "Write a friendly email to my team: the release is on track for Friday, two bugs are left, and every test passes. "
    "Ask who can review the last changes.")


def hy4_draft_ids(cfg: dict) -> Path | None:
    """The requests maya-hy4's --drafting auto times at its first start here (HY4_DRAFT_IDS): HY4_DRAFT_QS in the
    model's own chat template, thinking off - a line of token ids each, written once into the data folder (a file a
    tokenizer and template).  None: no tokenizer or template, or not written - the engine then answers slices of the
    measuring text."""
    tdir = Path(cfg.get("tokenizer") or "")
    vocab, tpl = tdir / "vocab.json", tdir / "chat_template.jinja"
    if not cfg.get("tokenizer") or not vocab.is_file() or not tpl.is_file():
        return None
    try:
        tag = hashlib.md5(vocab.read_bytes() + tpl.read_bytes()).hexdigest()[:10]
    except OSError:
        return None
    path = ROOT / "data" / f"hy4-draft-ids-{tag}.txt"
    if path.is_file():
        return path
    try:
        import strata_tokenizer as ST
        from serve.frontend import ChatTemplate
        tok, chat = ST.Tokenizer.from_dir(tdir), ChatTemplate(tpl)
        lines = [",".join(map(str, tok.encode(chat.render([{"role": "user", "content": q}], enable_thinking=False),
                                              parse_special=True))) for q in HY4_DRAFT_QS]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("# maya: requests in the model's chat template, a line each - the answers maya-hy4's "
                       "--drafting auto times at its first start on a PC\n" + "\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path
    except Exception:  # noqa: BLE001 - none: the engine times slices of the measuring text
        return None


IK2_DRAFT_FILE = ROOT / "data" / "ik2-drafting.txt"   # (maya-ik2's --drafting auto: this PC's choice, child_env)
IK2_DRAFT_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "The current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city's name."}},
                   "required": ["city"]}}}
IK2_DRAFT_QS = HY4_DRAFT_QS[:2] + (   # (chat, code - and a tool call: Inkling's drafting timed on all three)
    "What is the weather in Paris and in Rome right now? Use the tool for each city.",)


def ik2_draft_ids(cfg: dict) -> Path | None:
    """The requests maya-ik2 times its --drafting auto on (IK2_DRAFT_IDS): IK2_DRAFT_QS in the
    model's own chat template with thinking off (the last with IK2_DRAFT_TOOL offered) - a line of token ids each,
    written once into the data folder (a file a tokenizer and template).  None: not written - the engine then says it
    did not measure and drafts."""
    tdir = Path(cfg.get("tokenizer") or "")
    vocab, tpl = tdir / "vocab.json", tdir / "chat_template.jinja"
    if not cfg.get("tokenizer") or not vocab.is_file() or not tpl.is_file():
        return None
    try:
        tag = hashlib.md5(vocab.read_bytes() + tpl.read_bytes() + repr(IK2_DRAFT_QS).encode()).hexdigest()[:10]
    except OSError:
        return None
    path = ROOT / "data" / f"ik2-draft-ids-{tag}.txt"
    if path.is_file():
        return path
    try:
        import strata_tokenizer as ST
        from serve.frontend import ChatTemplate
        tok, chat = ST.Tokenizer.from_dir(tdir), ChatTemplate(tpl)
        lines = []
        for i, q in enumerate(IK2_DRAFT_QS):
            tools = [IK2_DRAFT_TOOL] if i == len(IK2_DRAFT_QS) - 1 else None
            text = chat.render([{"role": "user", "content": q}], tools=tools, enable_thinking=False,
                               reasoning_effort="none")
            lines.append(",".join(map(str, tok.encode(text, parse_special=True))))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("# maya: requests in the model's chat template, a line each - the answers maya-ik2's "
                       "--drafting auto times at its first start on a PC\n" + "\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path
    except Exception:  # noqa: BLE001 - none: the engine drafts without measuring
        return None


QWEN4_DRAFT_QS = HY4_DRAFT_QS   # (the same three: code, an explanation, plain text - the engine's trial is about
                                #  drafting, not about what the model is asked)


def qwen4_draft_ids(cfg: dict) -> Path | None:
    """The requests maya-qwen4moe's --drafting auto times at its first start here (MAYA_Q4_DRAFT_IDS): QWEN4_DRAFT_QS
    in the model's own chat template, thinking off - a line of token ids each, written once into the data folder (a
    file a tokenizer and template; its name hashes both, so another model or tokenizer writes its own).  None: no
    tokenizer or template, or not written - the engine then falls back to its backend's default and says it did not
    measure (off on the CPU, the MTP block on a GPU)."""
    tdir = Path(cfg.get("tokenizer") or "")
    vocab, tpl = tdir / "vocab.json", tdir / "chat_template.jinja"
    if not cfg.get("tokenizer") or not vocab.is_file() or not tpl.is_file():
        return None
    try:
        # (the vocabulary, its merges and the reader's switch file, when written: a model with another tokenizer must
        #  not reuse these ids)
        tokfiles = [p for p in (vocab, tdir / "merges.txt", tdir / "tokenizer.json") if p.is_file()]
        tag = hashlib.md5(b"".join(p.read_bytes() for p in tokfiles) + tpl.read_bytes() +
                          repr(QWEN4_DRAFT_QS).encode()).hexdigest()[:10]
    except OSError:
        return None
    path = ROOT / "data" / f"qwen4-draft-ids-{tag}.txt"
    if path.is_file():
        return path
    try:
        from serve.frontend import ChatTemplate
        from serve.qwen4_tokenizer import load_tokenizer as load_qwen4
        tok, chat = load_qwen4(tdir), ChatTemplate(tpl)
        if tok is None:
            return None   # (not a Qwen4 tokenizer directory: no ids are written for it)
        lines = [",".join(map(str, tok.encode(chat.render([{"role": "user", "content": q}], enable_thinking=False),
                                              parse_special=True))) for q in QWEN4_DRAFT_QS]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("# maya: requests in the model's chat template, a line each - the answers maya-qwen4moe's "
                       "--drafting auto times at its first start on a PC\n" + "\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path
    except Exception:  # noqa: BLE001 - none: the engine takes its backend's default
        return None


def child_env(cfg: dict) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = dict(os.environ)
    if gpu_list(cfg) and cfg.get("backend") == "hip":   # AMD: numbered as HIP numbers them (setup's KFD order)
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    elif gpu_list(cfg) and cfg.get("backend") not in ("metal", "intel"):   # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    # engine settings the config carries (AMD: the GEMM tuning table), under BOTH names: env_in left the config with the
    # older MAYA_ one, and some of the engines' settings are read by their MAYA_ name alone (issue #686)
    maya_names.export_env(env, cfg.get("env"))
    # Intel Arc SYCL on Linux/WSL2: enable Level Zero immediate command lists by default when the user has not set
    # them (neither in the shell environment nor in cfg["env"]). Windows is left untouched.
    _sycl_args = cfg.get("args") or []
    _is_sycl = (cfg.get("backend") in ("intel", "sycl") or
                ("--backend" in _sycl_args[:-1] and _sycl_args[_sycl_args.index("--backend") + 1] == "sycl"))
    if _is_sycl and sys.platform.startswith("linux"):
        env.setdefault("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "1")
        env.setdefault("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS", "1")
    # DeepSeek's fast prompt reading (the config's "fast_prefill", the Models page's switch, --fast-prefill on|off):
    # the long prompt's skip as a per-layer cone in maya-ds4 (DS4_YOCO_CONE).  Opt-in - the same sums, but a kernel's
    # choice goes by its row count, so the bits (and an answer) can shift slightly; a config without it: the engine's
    # default (off)
    if isinstance(cfg.get("fast_prefill"), bool):
        env["DS4_YOCO_CONE"] = "1" if cfg["fast_prefill"] else "0"
    # Hy4-flash's CPU lane: whether its 4-bit expert copies pay is measured once on this PC (the engine's timed turns,
    # once its experts are warm) and remembered in the data folder beside the expert profiles - per PC, model and
    # lane kernels (maya --speed-calibration measures again)
    # GLM's CPU lane: its timing (an expert on the CPU vs over PCIe), which plans the split of RAM-tier experts between
    # the CPU and the GPU, timed at the first start on this PC and kept - re-timed at every start it moved experts
    # between the two (other bits) and so the same request's greedy answer from start to start.  The entry is the
    # PC's (its CPU, the model, the card and the lane's threads), not a build's: an update keeps it, and with it the
    # answers; maya --speed-calibration times again and replaces it only when the new timing is clearly faster
    if models.family(cfg) == "glm":
        env.setdefault("MAYA_GLM_CPU_CAL", str(GLM_CPU_CAL_FILE))
    if models.family(cfg) == "hy4":
        env.setdefault("HY4_Q4X_FILE", str(HY4_LANE_FILE))
        # (... and the prompt route's rates - a chunk's experts outside VRAM streamed to the GPU or on the CPU lane -
        #  measured once on this PC, so the same prompt takes the same routes from start to start)
        env.setdefault("HY4_ROUTE_FILE", str(HY4_ROUTE_FILE))
        # (... and, with --drafting auto, which of no drafting, the MTP block and the DFly2 drafter decodes fastest -
        #  each loaded once with its own VRAM plan at the first start, before READY)
        env.setdefault("HY4_DRAFT_FILE", str(HY4_DRAFT_FILE))
        if "HY4_DRAFT_IDS" not in env and "--drafting" in (cfg.get("args") or []):
            ids = hy4_draft_ids(cfg)
            if ids is not None:
                env["HY4_DRAFT_IDS"] = str(ids)
        # (... and HY4_HOT's scores - which experts a start places in VRAM - learned by the first start, then kept as
        #  they are until maya --speed-calibration: a file a model in the data folder, not in its download)
        env.setdefault("HY4_HOT_FILE", str(hy4_hot_file(cfg)))
        # (... and, where this PC has no such file yet, the scores Maya ships for the model - a first start places the
        #  experts as every start after it; a file of its own, learned or left by maya --speed-calibration, wins)
        seed = hy4_hot_seed(cfg)
        if seed is not None:
            env.setdefault("HY4_HOT_SEED", str(seed))
        # (... and both measured at the first start on this PC before the engine says READY, on this install's docs
        #  in the model's tokens - not while the first answers read their prompts, 2.5-3x slower then)
        if "HY4_MEASURE_IDS" not in env:
            ids = hy4_measure_ids(cfg)
            if ids is not None:
                env["HY4_MEASURE_IDS"] = str(ids)
    # Inkling 2 (maya-ik2 --drafting auto): which of no drafting, the prompt lookup and the drafter decodes fastest -
    # measured once on this PC at the first start (before READY) on a chat, a code and a tool-call request in the
    # model's template, remembered in the data folder (maya --speed-calibration measures again: IK2_DRAFT_MEASURE)
    if models.family(cfg) == "ik2" and "--drafting" in (cfg.get("args") or []):
        env.setdefault("IK2_DRAFT_FILE", str(IK2_DRAFT_FILE))
        if "IK2_DRAFT_IDS" not in env:
            ids = ik2_draft_ids(cfg)
            if ids is not None:
                env["IK2_DRAFT_IDS"] = str(ids)
    # Qwen4-35B-A3B (maya-qwen4moe --drafting auto): the requests its first start measures drafting on - a chat, a
    # code and a plain one in the model's own template, its own tokenizer's ids, written once in the data folder.
    # Only for auto: every other --drafting already says what to draft with.
    if models.family(cfg) == "qwen4moe" and "MAYA_Q4_DRAFT_IDS" not in env:
        args = cfg.get("args") or []
        # (a config that names no mode: the engine's own default, auto - a config written by anything but today's
        #  setup starts in auto too, and the engine ignores the ids in every other mode)
        how = models.qwen4moe_draft_of(args)
        if how == "auto":
            ids = qwen4_draft_ids(cfg)
            if ids is not None:
                env["MAYA_Q4_DRAFT_IDS"] = str(ids)
    dirs =[d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": 256 + 1}         # (its <|im_end|>: the engine's own end of a turn, as the packs' eos is theirs)

    def encode(self, text, parse_special=False, plain=()):
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if parse_special and text.startswith(s, i) and not any(a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


# ------------------------------------------------------------------------------------------------ core
def prompt_memo_on() -> bool:
    """On unless MAYA_PROMPT_MEMO=0 (v1.1.55: the same token ids, a long agent turn prepared faster)."""
    return os.environ.get("MAYA_PROMPT_MEMO", "1") != "0"


TURN_TRACE = os.environ.get("MAYA_TURN_TRACE", "") not in ("", "0")
TURN = {}          # (MAYA_TURN_TRACE) this request's clock marks, CLOCK_MONOTONIC ms - the engine's trace line is on the same


def turn_mark(name: str) -> None:
    if TURN_TRACE:
        TURN[name] = time.monotonic() * 1000.0


def turn_print(n=None) -> None:
    if TURN_TRACE and TURN:
        t0 = TURN.get("http", min(TURN.values()))
        print("[maya] trace n=%s " % n + " ".join(f"{k}={v - t0:.1f}" for k, v in sorted(TURN.items(), key=lambda x: x[1])) +
              f" t0={t0:.1f}", flush=True)
        TURN.clear()


def common_prefix(a: str, b: str, block: int = 1 << 16) -> int:
    """The length of a's and b's common start: equal blocks by memcmp, the first unequal block in halves."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i:i + block] == b[i:i + block]:
        i += block
    if i >= n:
        return n
    lo, hi = i, min(i + block, n)   # (a[:lo] == b[:lo]; a[:hi] != b[:hi], or hi == n)
    while hi - lo > 1:
        m = (lo + hi) // 2
        if a[lo:m] == b[lo:m]:
            lo = m
        else:
            hi = m
    return lo + (1 if lo < n and a[lo] == b[lo] else 0)


class PromptMemo:
    """The marked prompt's literals and ids by increment (MAYA_PROMPT_MEMO), the same ids as unmark_literals and
    tok.encode over the whole prompt.  A new prompt starts as one of the last few: what comes before its last
    special token that surely is one in both is taken from there, and only the rest is unmarked and encoded.
    Why it is the same: encode splits at the special tokens the regex finds left to right and each piece between two is
    encoded alone; up to a token ending at least `longest` characters before the first difference the regex sees the
    same characters, so it finds the same tokens, and goes on from there as a run over the tail alone does.  The
    marks (the literals inside messages, which stay text) come from the marked prompt, compared as it is."""

    def __init__(self, tok, literals: dict[str, str], keep: int = 4):
        self.tok, self.marks, self.keep = tok, {v: k for k, v in literals.items()}, keep
        self.pat = getattr(tok, "_special_re", None)
        self.longest = max((len(s) for s in getattr(tok, "special_tokens", None) or ()), default=0)
        self.entries = []   # the newest last
        self.lock = threading.Lock()
        self.mark_re = None
        if self.marks:
            self.mark_re = re.compile("[" + "".join(map(re.escape, self.marks)) + "]")

    def usable(self) -> bool:
        return self.pat is not None and hasattr(self.tok, "_encode_segment")

    def _unmark(self, marked: str, m_at: int, t_at: int):
        """marked (from position m_at in the marked prompt, t_at in the text) -> its text, its marks' positions in the
        marked prompt, their spans in the text."""
        out, mpos, spans, pos, n = [], [], [], 0, t_at
        for m in self.mark_re.finditer(marked) if self.mark_re is not None else ():
            out.append(marked[pos:m.start()])
            n += m.start() - pos
            tag = self.marks[m.group(0)]
            out.append(tag)
            mpos.append(m_at + m.start())
            spans.append((n, n + len(tag)))
            n += len(tag)
            pos = m.end()
        out.append(marked[pos:])
        return "".join(out), mpos, spans

    def _encode(self, text: str, at: int, spans):
        """Tokenizer._encode_matching's loop over text (at: its position in the whole, spans in the whole's places),
        with where each emitted token ends -> ids, [(end in the whole, len(ids) there), ...]."""
        out, cuts, pos, tok = [], [], 0, self.tok
        it = iter(spans)
        upcoming = next(it, None)
        plain_end = 0
        for m in self.pat.finditer(text):
            start = m.start()
            while upcoming is not None and upcoming[0] - at <= start:
                plain_end = max(plain_end, upcoming[1] - at)
                upcoming = next(it, None)
            if start < plain_end:
                continue
            if start > pos:
                out.extend(tok._encode_segment(text[pos:start]))
            out.append(tok.special_tokens[m.group(0)])
            pos = m.end()
            cuts.append((at + pos, len(out)))
        if pos < len(text):
            out.extend(tok._encode_segment(text[pos:]))
        return out, cuts

    def encode(self, marked: str, changed: bool) -> list[int]:
        with self.lock:
            best, best_l = None, 0
            for e in self.entries:
                l = common_prefix(e["marked"], marked)
                # (a prompt whose first literal just appeared, or whose last just went, starts as one of the other kind
                #  too: both read the same text up to the first mark character, whichever of them is unmarked)
                if e["changed"] != changed:
                    if self.mark_re is None:
                        continue
                    if e["changed"]:
                        l = min(l, e["mpos"][0]) if e["mpos"] else l
                    else:
                        for ch in self.marks:   # (str.find per mark: this class's regex takes a microsecond a character)
                            i = e["marked"].find(ch, 0, l)
                            l = i if i >= 0 else l
                if l >= best_l:
                    best, best_l = e, l
            use, n_ids, m_at, t_at, c_sp, c_cut = None, 0, 0, 0, 0, 0
            if best is not None:
                mpos, spans, cuts = best["mpos"], best["spans"], best["cuts"]
                # the first difference in the text's places
                c = bisect.bisect_left(mpos, best_l)
                t_l = best_l if c == 0 else spans[c - 1][1] + (best_l - mpos[c - 1] - 1)
                # the last token that ended `longest` before it, whose end no span of plain text lies across
                k = bisect.bisect_right(cuts, (t_l - self.longest, 1 << 62)) - 1
                while k >= 0:
                    b = cuts[k][0]
                    c_sp = bisect.bisect_right(spans, (b, -1))       # (the spans starting before b)
                    if c_sp == 0 or spans[c_sp - 1][1] <= b:
                        break
                    k -= 1
                if k >= 0:
                    use, n_ids, c_cut = best, cuts[k][1], k + 1
                    t_at = cuts[k][0]
                    # the marked prompt's position of t_at: back over the marks before it
                    m_at = t_at if c_sp == 0 else mpos[c_sp - 1] + 1 + (t_at - spans[c_sp - 1][1])
            if use is None:
                text, mpos2, spans2 = self._unmark(marked, 0, 0) if changed else (marked, [], [])
                ids, cuts2 = self._encode(text, 0, spans2)
                entry = dict(marked=marked, changed=changed, text=text, mpos=mpos2, spans=spans2, cuts=cuts2, ids=ids)
            else:
                tail_m = marked[m_at:]
                t_text, t_mpos, t_spans = self._unmark(tail_m, m_at, t_at) if changed else (tail_m, [], [])
                t_ids, t_cuts = self._encode(t_text, t_at, t_spans)
                entry = dict(marked=marked, changed=changed, text=use["text"][:t_at] + t_text,
                             mpos=use["mpos"][:c_sp] + t_mpos, spans=use["spans"][:c_sp] + t_spans,
                             cuts=use["cuts"][:c_cut] + [(a, b + n_ids) for a, b in t_cuts],
                             ids=use["ids"][:n_ids] + t_ids)
            self.entries = [e for e in self.entries if e is not use and e["marked"] != marked][-(self.keep - 1):] + [entry]
            return list(entry["ids"])


def join_ids_memo(memo: dict, ids, block: int = 4096) -> str:
    """','.join of ids (MAYA_PROMPT_MEMO), the blocks that start as the last prompt's taken from its string."""
    ids = [int(t) for t in ids] if not isinstance(ids, list) else ids
    last, text, offs = memo.get("ids", ()), memo.get("text", ""), memo.get("offs", ())
    k = 0
    while k < len(offs) and (k + 1) * block <= min(len(ids), len(last)) and \
            ids[k * block:(k + 1) * block] == last[k * block:(k + 1) * block]:
        k += 1
    head, new_offs = text[:offs[k - 1]] if k else "", list(offs[:k])
    parts, at = [head] if k else [], len(head)
    for i in range(k * block, len(ids), block):
        s = ",".join(map(str, map(int, ids[i:i + block])))
        if at:
            s = "," + s
        parts.append(s)
        at += len(s)
        if i + block <= len(ids):
            new_offs.append(at)
    out = "".join(parts)
    memo.update(ids=list(ids), text=out, offs=new_offs)
    return out


def deepseek_restore_points_fast(ids, user_id, system_id=None, tail=512, least=None) -> dict:
    """deepseek_restore_points, the same result: the first turn by list.index, the last from the end."""
    least = RESTORE_LEAST if least is None else least
    if user_id is None or len(ids) < 2:
        return {}
    first = last = None
    try:
        first = ids.index(user_id)
    except ValueError:
        pass
    if first is not None:
        for i in range(len(ids) - 1, first - 1, -1):
            t = ids[i]
            if t == user_id or t == system_id:
                last = i
                break
    marks, out = [], {}
    if first is not None and first >= least:
        out["shared"] = first
    if last is not None and last >= least and last != first:
        marks.append(last)
    t = len(ids) - tail
    if tail > 0 and t >= least and (last is None or t > last):
        out["tail"] = t
    if marks:
        out["marks"] = sorted(marks)
    return out


# MAYA_REUSE_CHECK=1: a long conversation read again from far back although the engine held it.  The DeepSeek
# engine's DS4_REUSE_CHECK=1 says, for each request, where its prompt first differs from the states it holds
# (`NOTE reuse-check rid=<id> ... first_diff=<n> ...`); the server names the turn of the conversation as rendered that
# token falls in - its place among the turns, its role, how deep into it - so a change a client made to its history
# shows without its text.  Off by default; off, nothing is computed and no line is added.
def reuse_check_on() -> bool:
    """MAYA_REUSE_CHECK=1: the reuse-check lines (anything else: off)."""
    return os.environ.get("MAYA_REUSE_CHECK", "") == "1"


def deepseek_turns(ids, openers: dict, tool_head=(), think_end=None) -> list:
    """The turns of a DeepSeek prompt as the template rendered it -> [(start, role, think_end_at), ...] in order.  A
    turn opens with its role's special token (openers: id -> role; <｜System｜>, <｜User｜>, <｜Assistant｜>,
    <｜latest_reminder｜>), the template's own and never a message's text (render_ids).  So the tool results after an
    answer and a user message after them are one user turn, as DeepSeek renders them (merge_tool_messages), and the
    prompt's last turn is the open answer's <｜Assistant｜>.  A user turn whose first block is a tool result (its ids
    start with tool_head, <tool_result>'s leading pieces) is "tool".  think_end_at: an assistant turn's </think> (-1:
    none).  By list.index, a pass an opener (DeepSeek's tokenizer: 6.5 ms for 190K ids, 399 turns, measured)."""
    ids = ids if isinstance(ids, list) else list(ids)
    found = []
    for oid, role in openers.items():
        if oid is None:
            continue
        i = -1
        while True:
            try:
                i = ids.index(oid, i + 1)
            except ValueError:
                break
            found.append((i, role))
    found.sort()
    head, turns = list(tool_head), []
    for k, (s, role) in enumerate(found):
        end = found[k + 1][0] if k + 1 < len(found) else len(ids)
        if role == "user" and head and ids[s + 1:s + 1 + len(head)] == head:
            role = "tool"
        te = -1
        if role == "assistant" and think_end is not None:
            try:
                te = ids.index(think_end, s + 1, end)
            except ValueError:
                pass
        turns.append((s, role, te))
    return turns


def turn_at(turns: list, pos: int) -> tuple:
    """(k, role, into, part) of token `pos` in deepseek_turns' turns: k counts from 1 (0: before the first turn, the
    BOS), into = pos - its turn's opener, part = "reasoning" (up to its </think>) or "answer" (after it) in an
    assistant turn that has a </think>, else ""."""
    k = bisect.bisect_right([t[0] for t in turns], pos)
    if k == 0:
        return 0, "start", pos, ""
    s, role, te = turns[k - 1]
    part = ("answer" if pos > te else "reasoning") if role == "assistant" and te >= 0 else ""
    return k, role, pos - s, part


def reuse_check_text(turns: list, n: int, first_diff: int, rid=None, reused=None) -> str:
    """The server's reuse-check line for the engine's: where first_diff (and the reuse the engine took) fall in
    the conversation as rendered.  Positions, roles and counts only - no text, no token ids."""
    def where(pos, short=False):
        if pos >= n:   # (an identical prompt sent again; or a continuation's longer prompt - the server's own call)
            return f"the end of the {n}-token prompt or past it (no difference inside it)"
        k, role, into, part = turn_at(turns, pos)
        return (f"message #{k}{'' if short else f' of {len(turns)}'} (role {role}{', ' + part if part else ''}, "
                f"{into} tokens into that message)")
    s = f"[maya] reuse-check: first_diff token {first_diff} = {where(first_diff)}"
    if reused is not None and reused >= 0:
        s += f"; reused {reused} = " + (where(reused, True) if reused > 0 else "none")
    if rid is not None and rid >= 0:
        s += f"; rid {rid}"
    return s


class Detokenizer:
    """Incremental decode: each token's bytes go through an incremental UTF-8 decoder, which emits the complete
    characters and holds a multi-byte character split across tokens until it is complete (invalid bytes become
    U+FFFD, as a whole decode with errors="replace" makes them).  Constant time per token - the old re-decode of
    every generated id cost 2 ms per token after 8K tokens and 4 ms after 16K (perf-review F-1).  A tokenizer
    without `token_bytes` (the tests' byte tokenizer) keeps the re-decode."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


def speculation_modes(info: dict, dspark=None, lookup=None) -> list:
    """The drafters an engine runs with, for the Monitor's Speculation: DSpark (DeepSeek's server says, MiniMax's engine
    itself), DFlash2 or MTP (GLM's INFO dflash= / mtp=: its DFlash decode takes the request first, else MTP; CYBER-FROST's
    mtp=) and the prompt lookup (CYBER-FROST's INFO lookup=, DeepSeek's --suffix-draft).  Empty: drafting is off."""
    def on(v):
        try:
            return float(v) > 0
        except (TypeError, ValueError):
            return False
    if info.get("engine_kind") in ("ling", "nemochonk", "qwen4moe") and "spec" in info:
        # (maya-ling / maya-nemochonk / maya-qwen4moe INFO spec=: what its start decided - mtp+lookup, mtp, lookup or off/none;
        #  mtp= alone only says whether the draft block is loaded)
        return [{"mtp": "MTP", "lookup": "Lookup"}[p] for p in str(info["spec"]).split("+") if p in ("mtp", "lookup")]
    modes = []
    ds = dspark if dspark is not None else info.get("dspark")
    if on(ds):
        modes.append("DSpark")
    if on(info.get("dflash")):
        modes.append("DFlash2")
    elif on(info.get("mtp")):
        modes.append("MTP")
    elif on(info.get("dfly2")):                        # (maya-hy4's DFly2 drafter: its INFO dfly2=)
        modes.append("DFly2")
    lk = lookup if lookup is not None else info.get("lookup")
    if on(lk):
        modes.append("Lookup")
    return modes


def request_spec_off(sampling) -> bool:
    """A request that switches drafting off for itself (the GLM engine's spec=1: the plain token loop)."""
    tune = (sampling or {}).get("strata_tune")
    return isinstance(tune, dict) and tune.get("spec") == 1 and not isinstance(tune.get("spec"), bool)


_REQ_IDS = itertools.count(1)      # RequestStat.id: a request's own number, oldest first (the Monitor's bars keep their order)


class RequestStat:
    """One request's live figures: when its first answer token came (None while it reads the prompt) and its
    (time, generated) samples over RATE_WINDOW_S for the live decode rate.  Also its place on the Monitor's
    per-request bars (live.requests): holding = it has the engine now (not waiting for its turn or between fair
    slices), progress = its own prompt read (read, total, reused, ms) from its PP lines."""

    def __init__(self):
        self.id = next(_REQ_IDS)
        self.first_token = None
        self.spec_off = False                           # it asked for no drafting (spec=1)
        self.generated = 0
        self.phase = "reading the prompt"
        self.prompt_tokens = 0
        self.started = None
        self.max_tokens = None
        self.arrived = None                             # when its request came in (it may wait in line a while)
        self.holding = False                            # it has the engine now (False: queued for its turn, or a slice)
        self.progress = None                            # its prompt read (read, total, reused, ms) - its own PP lines
        self.prefill_tok_s_mean = None                  # its prompt-read rate (tokens/s) - its own PP lines
        self.base = None                                # (time, generated) at the window's start: the rate counts from it
        self.samples = collections.deque(maxlen=4096)   # the samples inside the window, oldest first
        self.model = None                               # runtime ID at admission
        self.switch_s = 0
        self.load_s = 0
        self.api = None
        self.prompt_excerpt = None

    def clear(self):
        self.base = None
        self.samples.clear()

    def _slide(self, now):
        while self.samples and self.samples[0][0] <= now - RATE_WINDOW_S:
            self.base = self.samples.popleft()

    def note(self, now, n):
        self.samples.append((now, n))
        self._slide(now)

    def tok_s(self, now) -> float:
        """From `base` (the last sample at or before now - RATE_WINDOW_S) to the newest.  Measuring from the first
        sample INSIDE the window read a burst after a long quiet stretch (tokens held up, then sent at once) as its size
        over a fraction of a second - a 300-token burst and a token 0.3 s later read ~1000 tok/s.  Younger than
        RATE_MIN_SPAN_S: the mean so far, span floored."""
        self._slide(now)
        start = self.base or (self.samples[0] if self.samples else None)
        if start is None:
            return 0.0
        t1, n1 = self.samples[-1] if self.samples else self.base
        if t1 - start[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (n1 - start[1]) / (t1 - start[0]))
        return (n1 - start[1] + 1) / max(RATE_MIN_SPAN_S, now - start[0])


from serve.residency import LoadDenied, LoadRejected, Residency, Unavailable


def model_switching_enabled(cfg):
    """Listener-wide experimental policy; model management authorization is still required."""
    env = cfg.get('env') or {}
    value = env.get(maya_names.read_as('MAYA_MODEL_SWITCHING'),
                    env.get('MAYA_MODEL_SWITCHING', os.getenv('MAYA_MODEL_SWITCHING', '0')))
    return str(value).strip().lower() in ('1', 'true', 'on', 'yes')


class Service:
    # Inkling 2 Small (main(): its config): a picture with thinking off gets the model's thinking segment, hidden
    # (prepare, IK2_HIDDEN_THINK).  Mini answers those plainly in its text segment and keeps it, as before.
    ik2_hidden_think = False

    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.fit_max_tokens = fit_max_tokens          # --fit-max-tokens: clamp the output cap instead of 400
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.default_effort = None                    # the run config's `reasoning_effort`: a request without one
        self.shared = {}                              # the web app's Chat settings for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        self.fifo = FairLock()
        self.stopping = False            # the server is ending: a request still queued is refused, not started
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        self.response_limits = limits_from_env()
        self.responses = ResponseStore.from_limits(self.response_limits)
        self.response_jobs = BackgroundJobs(self.responses, self.response_limits)
        # pages on OTHER origins allowed to call /v1/* from a browser (CORS; the config's "cors_origins"): exact origins
        # like "http://127.0.0.1:8090", or "*" for every page.  Empty = no CORS headers at all.
        self.cors_origins: list[str] = []
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self.active = 0                                 # requests with the engine now (several: READY multi=<n>)
        self.current_requests: set[RequestStat] = set()  # the requests decoding now: first token to the end of run()
        self.latest_request: RequestStat | None = None  # the request that last got the engine
        self.live_requests: list[RequestStat] = []      # every request in the server now (queued, reading or writing)
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # Consent is listener-wide and off by default: API authentication alone is not consent
        # to retain decoded system/tool text. In-memory only; bounded by history's 500 rows.
        self.monitor_prompts = os.getenv('MAYA_MONITOR_PROMPTS', '0').strip().lower() in ('1', 'true', 'on', 'yes')
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0,
                       "peak_decode": None}   # the fastest answer's decode: {tok_s, tokens, time} (PEAK_MIN_TOKENS+)
        # the loop guard (serve/loop_guard.py; MAYA_LOOP_GUARD=0 / "loop_guard": false: off) and what it did since
        # the server started: loops seen, and how each was broken (the Monitor's totals, /metrics, Prometheus)
        self.loop_guard = True
        self.loop_guard_counts = {"detected": 0, "penalised": 0, "thinking_closed": 0, "stopped": 0, "tool_repeats": 0,
                                  "tool_blocked": 0, "collapsed": 0, "kept_going": 0}
        self.loop_guard_storms = 0                       # (of them, the word storms the fragment detector saw)
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.status_lock = threading.Lock()
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        self.config_path = None                          # the run config (a context change is saved into it)
        self.savings = None                              # serve/savings.py's Ledger: what the API would have charged
        self.model_dir = None                            # the model's folder (free disk on the dashboard)
        self.pack_model_name = None                      # GGUF general.name recorded in ds4.txt (1017 vs 1214)
        self.model_label = None                          # what runs, as users see it: "MiniMax M3.1 · Maya-XS"
        self.trained_context = None                      # what the model was trained for (its GGUF): the slider's top
        self.lookup = None                               # DeepSeek's prompt lookup (--suffix-draft above 0); the others' INFO says
        self.dspark = None                               # DeepSeek's: drafts with its DSpark blocks (its engine's INFO
        #                                                  does not say: the config's --dspark and the pack's drafter)
        self.reload = None                               # a context change: {state, from, to, started, error}
        # "idle_unload_s" / --idle-unload (as Strata's): after this long without a request the engine ends, giving back
        # its GPU memory and its pinned RAM tier, and the next request starts it again (0: never).  With
        # MAYA_GLM_SLOT_KEEP=1 the conversation in the model is kept on disk across it.
        self.idle_unload_s = 0.0
        self.keep_alive_s = None                          # a request's keep_alive (None: idle_unload_s; -1: never)
        self.puller = None                               # serve/model_pull.py: the one model download (the Models page, /api/pull)
        self.unloaded = False                            # the engine was ended by the idle unload (not by a crash)
        self._engine_start = threading.Lock()            # ensure_engine: one start, also with --parallel's requests
        self.updater = Updater(MAYA_VERSION)             # About > Updates: a newer release, and updating to it
        # The ids that end an answer server-side.  A string that is not a special token in this vocabulary
        # (GLM-5.3 has no <|im_end|>) encodes to its TEXT pieces, whose ids occur inside ordinary answers -
        # stopping on them would cut generation at any '<'.  Only single-token (real special) encodings count.
        def _special_ids(s: str) -> list[int]:
            ids = tokenizer.encode(s, parse_special=True)
            return ids if len(ids) == 1 else []
        # GLM ends an assistant turn with the next role's token (<|user|> / <|observation|>): the engine stops on it,
        # and it must not reach the answer's text either.  GLM-5.3-Flash can also emit special <|assistant|> (154828)
        # or <|system|> (154826) after a completed answer and start a second reasoning cycle; MAYA_GLM_ROLE_STOP=1
        # (opt-in, the engine reads it too) stops on those at the token-id level ONLY (never in stop_texts), so a literal
        # "<|assistant|>" in code / JSON / prose (ordinary BPE pieces) stays intact
        glm_role_stop = os.environ.get("MAYA_GLM_ROLE_STOP", "").strip().lower() in ("1", "true", "on", "yes")
        glm_turn_ids = (_special_ids("<|assistant|>") + _special_ids("<|system|>")) \
            if (glm_role_stop and _special_ids("<|user|>") and _special_ids("<|observation|>") and
                _special_ids("<|assistant|>")) else []
        self.stop_ids = set(_special_ids(IM_END) + _special_ids("</s>") + _special_ids("<|endoftext|>") +
                            _special_ids("<|user|>") + _special_ids("<|observation|>") + glm_turn_ids +
                            # DeepSeek-V4.1 ends a turn with its EOS (and would start the next with <｜User｜>)
                            _special_ids("<｜end▁of▁sentence｜>") + _special_ids("<｜User｜>") +
                            # MiniMax-M3.1 with [e~[ (and would start the next turn with ]~b])
                            _special_ids("[e~[") + _special_ids("]~b]") +
                            # Inkling 2 with <|content_model_end_sampling|>
                            _special_ids("<|content_model_end_sampling|>") +
                            # Ling-3.2-air ends a turn with <|role_end|>
                            _special_ids("<|role_end|>") +
                            # Hy4-flash with <｜hy_end:..｜> (and would start the next turn with <｜hy_start:..｜>)
                            (_special_ids("<｜hy_end%s｜>" % template.hy4_tag) +
                             _special_ids("<｜hy_start%s｜>" % template.hy4_tag)
                             if getattr(template, "hy4", False) else []))
        # DeepSeek's turn openers: where its last user turn starts and its system prompt ends (MAYA_DS4_RESTORE_POINTS)
        self.ds_user_id = (_special_ids("<｜User｜>") or [None])[0]
        self.ds_system_id = (_special_ids("<｜System｜>") or [None])[0]
        self.ling_human_seq = list(self.tok.encode("<role>HUMAN</role>")) if getattr(template, "ling", False) else []
        # ... and a model that spells a role marker out of ordinary pieces ('<|', 'user', '|>') has ended its turn just
        # the same: the text stops there.  Only markers that are special tokens in this vocabulary count.
        self.stop_texts = [s for s in ("<|user|>", "<|observation|>", "<|endoftext|>", "<｜end▁of▁sentence｜>", "<｜User｜>",
                                       "[e~[", "]~b]")
                           if _special_ids(s)]
        # the thinking budget (run config `thinking_budget`, tokens; 0 = none): a reasoning block that reaches it is
        # closed with the template's </think> and the answer follows - GLM at High can plan for 14k+ tokens
        self.think_budget = 0
        # GLM-5.3 (glm-dsa), a request that asks for Max itself (the owner, 2026-11-07): up to this budget in
        # think_budget's place (run(): as far as its room allows, THINK_LONG_RESERVE) while think_budget is the default
        # (main sets it: maya_quants.GLM53_MAX_THINK_BUDGET); a budget the user sets on the dashboard clears it.  0 = the
        # same budget at every level (every other model)
        self.think_budget_max = 0
        # (MiniMax-M3.1 closes its reasoning with </mm:think>; its vocabulary may hold a plain "</think>" too)
        # (Hy4-flash with its suffixed </think:..>, which the pack's tokenizer names </think> in what the server reads)
        end = _special_ids("</mm:think>") if getattr(template, "minimax", False) else \
            (_special_ids("</think%s>" % template.hy4_tag) or _special_ids("</think>")) \
            if getattr(template, "hy4", False) else (_special_ids("[/THINK]") if getattr(template, "nemochonk", False)
                                                       else _special_ids("</think>"))
        self.think_end_id = end[0] if end else None
        # Inkling 2 writes no think tags: its reasoning is a typed segment, <|content_thinking|> ... <|end_message|>,
        # and its answer the next message's <|message_model|><|content_text|> (or a call).  Its thinking budget closes
        # a segment with think_close_ids (the segment's end and the next message's opening); the engine does it
        # (maya-ik2's GEN think_*: its decode forces the close, no stop and restart) - think_end_id stays None
        self.think_open_id, self.think_close_ids, self.think_text_id = None, [], None
        if getattr(template, "inkling", False):
            op, em, mm, tx = (_special_ids(s) for s in ("<|content_thinking|>", "<|end_message|>", "<|message_model|>",
                                                       "<|content_text|>"))
            if op and em and mm and tx:
                self.think_open_id, self.think_close_ids, self.think_text_id = op[0], [em[0], mm[0]], tx[0]
        # NemoChonk / Mistral 5: the model writes [THINK] as token 34 before its reasoning and [/THINK] as token 35
        # at its end (the end id is set above from [/THINK]); the opening token's text is dropped from the reasoning.
        if getattr(template, "nemochonk", False):
            op = _special_ids("[THINK]")
            if op:
                self.think_open_id = op[0]
        # the tokens the engine itself ends a request at, whatever the server does (see THINK_RESTARTS): a pack
        # tokenizer that names its "eos" (DeepSeek's, MiniMax's: their engines' --eos default) ends there only; the
        # GLM/Qwen engine ends at every turn-end token of its vocabulary (GLM: <|endoftext|>, <|user|>,
        # <|observation|>), and its tokenizer names them by their GGUF keys - all of stop_ids then
        sid = getattr(tokenizer, "special_ids", None) or {}
        self.eos_ids = {sid["eos"]} if isinstance(sid.get("eos"), int) else set(self.stop_ids)
        # Qwen4: the engine's own end set (INFO eos) is eos_ids and joins the stop ids; its turns: the restore points
        self.q4_turns = qwen4moe_chat.Turns(tokenizer) if getattr(template, "qwen4", False) else None
        if self.q4_turns is not None:
            self.stop_ids, self.eos_ids = qwen4moe_chat.stop_sets(tokenizer, getattr(engine, "info", None),
                                                                  self.stop_ids)
        # (Qwen4: <tool_call> ends the reasoning too, and the thinking budget with it)
        self.q4_call_id = qwen4moe_chat.call_open_id(tokenizer) if self.q4_turns is not None else None
        # the special literals that stay text inside a message (frontend.mark_literals): every one the vocabulary has
        self.literals = literal_tags(getattr(tokenizer, "special_tokens", None))

    def ablate_state(self) -> dict:
        """Refusal ablation as /health and /props tell it: whether the engine loaded a direction (INFO ablate=1), the
        default for requests that leave `ablate` out (the Models page's), and why it is not there."""
        loaded = (getattr(self.engine, "info", None) or {}).get("ablate") == 1
        return {"available": loaded, "default": loaded and self.sampling_defaults.get("ablate") is True,
                "why": "" if loaded else
                (getattr(self, "ablate_why", "") or "no refusal direction loaded for this model")}

    def check_request(self, req: dict) -> None:
        """A request's sampling fields and logit_bias, checked (a ValueError is the 400) and kept in the form the engine
        line takes, before anything is sent.  A logit_bias needs an engine that applies it (INFO logit_bias=1): an
        older one would answer as if it had none."""
        check_request_sampling(req)
        tb = request_think_budget(req)
        if tb is not None:
            req["thinking_budget"] = tb
            if req.get("reasoning_budget") is not None:
                req["reasoning_budget"] = tb
        ar = request_answer_reserve(req)
        if ar is not None:
            req["answer_reserve"] = ar
        bias = logit_bias_of(req.get("logit_bias"), len(getattr(self.tok, "tokens", None) or ()) or None)
        if bias and (getattr(self.engine, "info", None) or {}).get("logit_bias") != 1:
            raise ValueError("logit_bias: this engine does not apply token biases - update Maya (./maya.sh --setup)")
        # ablate (Maya's refusal ablation, the same name on every API): true / false; true needs an engine that loaded a
        # direction (INFO ablate=1) - else the answer would come back unchanged, which a client could not tell
        ablate = req.get("ablate")
        if ablate is not None and not isinstance(ablate, bool):
            raise ValueError("ablate: true or false")
        if ablate is True and (getattr(self.engine, "info", None) or {}).get("ablate") != 1:
            raise ValueError("ablate: this model has no refusal direction loaded (the Models page: a direction file "
                             "for it, and the switch on)")
        # ignore_eos (vLLM's and llama.cpp's): the tokens that end an answer are banned, so it runs to max_tokens - as
        # llama.cpp does it, through the logit bias, so the text past the model's natural end stays text it would write
        ignore = req.get("ignore_eos")
        if ignore is not None and not isinstance(ignore, bool):
            raise ValueError("ignore_eos: true or false")
        if ignore:
            try:
                limit = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)
            except (TypeError, ValueError):
                limit = 0
            if limit <= 0:
                raise ValueError("ignore_eos: needs max_tokens (the answer would run until the context is full)")
            if (getattr(self.engine, "info", None) or {}).get("logit_bias") != 1:
                raise ValueError("ignore_eos: this engine does not apply token biases - update Maya (./maya.sh --setup)")
            bias = {**bias, **{t: -100.0 for t in sorted(self.stop_ids | self.eos_ids)}}
        if "logit_bias" in req or ignore:
            req["logit_bias"] = bias
        # logprobs need an engine that writes them (INFO logprobs=<n>: the DeepSeek engine); another would answer
        # without them, which a client that asked could not tell from a bug
        n = logprobs_of(req)
        if isinstance(req.get("top_logprobs"), str):
            req["top_logprobs"] = n
        top = (getattr(self.engine, "info", None) or {}).get("logprobs")
        if n is not None and not (isinstance(top, int) and top >= n):
            raise ValueError("logprobs: this model's engine does not report token log-probabilities (the DeepSeek "
                             "engine does - update Maya (./maya.sh --setup) if it is that one)")
        # id_slot (llama.cpp's): pin the request to one conversation (GEN slot=<n>); only engines that advertise
        # INFO slot=1 honour it - others would silently ignore it
        slot = req.get("id_slot")
        if slot is not None:
            if isinstance(slot, bool) or not isinstance(slot, int) or slot < -1:
                raise ValueError("id_slot: an integer >= 0 (or -1 for auto) is needed")
            if slot >= 0:
                info = getattr(self.engine, "info", None) or {}
                if info.get("slot") != 1:
                    eng = info.get("engine_kind") or info.get("engine") or "this engine"
                    raise ValueError(f"id_slot is not supported by {eng}")
                n_slots = getattr(self.engine, "multi", 0) or 1
                if slot >= n_slots:
                    raise ValueError(
                        f"id_slot={slot} is out of range (this engine has {n_slots} "
                        f"conversation{'s' if n_slots != 1 else ''}: 0..{n_slots - 1})")

    def _is_deepseek_1214(self) -> bool:
        """Select DeepSeek-V4.1-Flash-1214's span-based tokenization (keeps 1017 models unchanged)."""
        if not getattr(self.template, "deepseek", False):
            return False
        if getattr(self.template, "deepseek_1214", False):
            return True
        return any("1214" in str(v or "") for v in (self.model, self.model_label, self.model_dir, self.pack_model_name))

    def render_ids(self, messages, tools, kwargs, suffix="") -> list[int]:
        """The template rendered for `messages` and `tools` (+ `suffix`, text the server appends to the prompt) and
        tokenized.  A special token's text inside a message or a tool is encoded as that text; only the literals the
        template (or the suffix) writes are special tokens."""
        turn_mark("render_start")
        if self._is_deepseek_1214():
            # DeepSeek-V4.1-Flash-1214: encoding.py returns a _Prompt whose special_spans mark every template control
            # token, genuine image placeholder, and assistant-only grounding marker (<｜ref｜>, <｜box｜>, <｜point｜>,
            # <｜polygon｜>).  Everything outside those spans is tokenized as ordinary literal text.
            prompt = self.template.render(messages, tools=tools, **kwargs)
            turn_mark("rendered")
            plain = plain_spans_for_prompt(prompt)
            return self.tok.encode(str(prompt) + suffix, parse_special=True, plain=plain)
        memo = prompt_memo_on()
        if memo:
            if getattr(self, "_lit_memo", None) is None:   # (_prompt_memo first: another request's thread reads it once _lit_memo is set)
                self._prompt_memo = PromptMemo(self.tok, self.literals)
                self._lit_memo = LiteralMemo(self.literals)
            marked, marked_tools, changed = self._lit_memo.mark_literals(messages, tools)
        else:
            marked, marked_tools, changed = mark_literals(messages, tools, self.literals)
        turn_mark("marked")
        prompt = self.template.render(marked, tools=marked_tools, **kwargs)
        turn_mark("rendered")
        if kwargs.get("enable_thinking") is False and prompt.endswith("<think>"):
            # GLM-5.3's template opens the thinking block whatever it is told (no enable_thinking, and an effort it
            # does not know means 'max'): with thinking off the answer was written inside an open <think>.  Close
            # it empty, the form the same template writes for a past turn that did not think.
            prompt += "</think>"
        if memo and not suffix and self._prompt_memo.usable():
            ids = self._prompt_memo.encode(prompt, changed)
            turn_mark("encoded")
            if os.environ.get("MAYA_PROMPT_MEMO") == "verify":   # (the whole way too: a test's, every prompt)
                if changed:
                    p2, plain = unmark_literals(prompt, self.literals)
                    full = self.tok.encode(p2, parse_special=True, plain=plain)
                else:
                    full = self.tok.encode(prompt, parse_special=True)
                if full != ids:
                    raise RuntimeError("MAYA_PROMPT_MEMO: the ids differ from the whole prompt's")
                print(f"[maya] prompt memo verified: {len(ids)} ids", flush=True)
            return ids
        if not changed:
            return self.tok.encode(prompt + suffix, parse_special=True)
        prompt, plain = unmark_literals(prompt, self.literals)
        return self.tok.encode(prompt + suffix, parse_special=True, plain=plain)

    def reuse_turns(self, ids) -> dict:
        """MAYA_REUSE_CHECK=1: a DeepSeek prompt's turns (deepseek_turns) for the engine's reuse-check line ->
        {"n": len(ids), "turns": [...]}.  The openers' ids and <tool_result>'s leading pieces are found once."""
        spec = getattr(self, "_ds_turn_spec", None)
        if spec is None:
            def one(s):
                v = self.tok.encode(s, parse_special=True)
                return v[0] if len(v) == 1 else None
            openers = {one("<｜System｜>"): "system", one("<｜User｜>"): "user", one("<｜Assistant｜>"): "assistant",
                       one("<｜latest_reminder｜>"): "latest_reminder"}
            head = list(self.tok.encode("<tool_result>"))
            spec = self._ds_turn_spec = (openers, head[:-1] or head)   # (its last piece may join the result's text)
        openers, head = spec
        return {"n": len(ids), "turns": deepseek_turns(ids, openers, head, self.think_end_id)}

    def set_shared(self, defaults) -> dict:
        """The Chat settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(defaults)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[maya] could not save the shared settings: {e}", flush=True)
        return self.shared

    def with_shared(self, req: dict, api: str) -> dict:
        """The request with the shared thinking level and max tokens filled in where it has none of its own."""
        s = self.shared
        if not s:
            return req
        req = dict(req)
        if "max_tokens" in s and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = s["max_tokens"]
        effort = s.get("reasoning_effort")
        filled = False
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if not req.get("reasoning_effort") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
                    filled = True
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
                filled = True
        if filled and getattr(getattr(self, "template", None), "glm_dsa", False):
            req["_level_shared"] = True     # (GLM-5.3: the shared level is not the request's own ask - asked_max)
        return req

    def close_for_restart(self):
        """Before the server ends for an update: the engine, the pictures encoder and the MCP servers stop first."""
        for part in (self.response_jobs, self.engine, self.vision, self.mcp):
            try:
                if part is not None and hasattr(part, "close"):
                    part.close()
            except Exception as e:  # noqa: BLE001 - ending anyway
                print(f"[maya] stopping {type(part).__name__}: {e}", flush=True)

    def alone_reason(self, sampling: dict, pictures) -> str | None:
        """Two GPUs (serve/mixed_gpus.py): why this request runs on the AMD GPU alone - None: on both."""
        if not hasattr(self.engine, "use"):
            return None
        if pictures:
            return "has pictures"
        if logprobs_asked(sampling) is not None:
            return "asks for log-probabilities"
        if sampling.get("ablate", self.sampling_defaults.get("ablate")) is True:
            return "uses refusal ablation"
        return None

    def engine_for(self, alone: str | None):
        """Two GPUs: the engines for this request (the caller holds the FIFO) - see MixedEngine.use."""
        use = getattr(self.engine, "use", None)
        if use is not None:
            with self._engine_start:
                use(alone)

    def _sync_engine_lifecycle(self):
        """Publish the actual resident after restart/recovery, before releasing its pin."""
        self.unloaded = hasattr(self.engine, 'alive') and not self.engine.alive()
        places = max(1, int(getattr(self.engine, 'multi', 0) or 1))
        if places != self.fifo.capacity:
            self.fifo.set_capacity(places)
        gate = self.residency
        if gate:
            with gate.cv:
                gate.capacity = places
                state = 'unloaded' if self.unloaded else 'ready'
                if gate.state == 'loading':
                    # A swap queued behind this pinned mutation must retain its
                    # transition, but reject planning against the *new* resident state.
                    if gate.load_started is None:
                        gate._before_load = state
                else:
                    gate.state = state
                gate.cv.notify_all()

    def ensure_engine(self):
        """The engine running (the caller holds the FIFO): started again after an idle unload, or after it died in an
        earlier request (issue #27) instead of failing every request.  With --parallel several requests hold a place
        each: the first one starts it, the others wait for that start."""
        if not hasattr(self.engine, "alive"):
            return
        with self._engine_start:
            if self.engine.alive():                      # (another request started it meanwhile)
                self._sync_engine_lifecycle()
                return
            if self.unloaded:
                print("[maya] loading the model again after an idle unload (a minute or so) ...", flush=True)
            else:
                code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
                print(f"[maya] the engine had stopped (exit code {code}); starting it again "
                      "(a minute or two) ...", flush=True)
            try:
                self.engine.restart()
            finally:
                self._sync_engine_lifecycle()
            with self.status_lock:
                self.last_request_at = time.time()
            print("[maya] the engine is running again", flush=True)

    def unload(self, idle_for: float | None = None) -> str:
        g = self.residency
        if g is None:
            return self._unload(idle_for)
        with g.cv:
            if g.active or g.queue or g.state == 'loading':
                return 'busy'
            result = self._unload(idle_for)
            if result == 'unloaded':
                g.state = 'unloaded'
                g.cv.notify_all()
            return result

    def _unload(self, idle_for: float | None = None) -> str:
        """End the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, a context
        reload is on, or - with idle_for - one ran more recently than that) or "unsupported"."""
        if not (hasattr(self.engine, "close") and hasattr(self.engine, "restart") and hasattr(self.engine, "alive")):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):        # every place: nothing runs or waits for the engine
            return "busy"
        try:
            if not self.engine.alive():
                return "not loaded"
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued") or self.active:
                    return "busy"
                if self.reload and self.reload.get("state") in ("waiting", "running"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            # QUIT (close: with MAYA_GLM_SLOT_KEEP the engine first writes the conversation it holds), then the GPU has
            # its memory back.  (StrataEngine.stop is the request's STOP, not the engine's end.)
            self.engine.close()
            self.engine.ended = True
            pid = getattr(getattr(self.engine, "proc", None), "pid", None)
            if pid is not None:
                wait_gpu_release(pid)
            self.unloaded = True
            print(f"[maya] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''} (GPU memory and the "
                  "RAM tier given back); the next request loads it again", flush=True)
            return "unloaded"
        finally:
            self.fifo.release()

    def idle_limit(self) -> float:
        """Seconds without a request before the model unloads: the last request's keep_alive, else the config's
        idle_unload_s; 0 = never."""
        ka = self.keep_alive_s
        if ka is None:
            return self.idle_unload_s
        return 0.0 if ka < 0 else ka

    def start_idle_unload(self):
        if not hasattr(self.engine, "close"):
            return
        if self.idle_unload_s:
            print(f"[maya] the model unloads after {self.idle_unload_s:g} s without requests", flush=True)

        def loop():
            while True:
                limit = self.idle_limit()
                time.sleep(max(1.0, min(30.0, (limit or 120.0) / 4)))
                limit = self.idle_limit()
                if not limit:
                    continue
                try:
                    self.unload(idle_for=limit)
                except Exception as e:  # noqa: BLE001 - tried again at the next turn; the thread keeps running
                    print(f"[maya] idle unload: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def reloading(self) -> bool:
        with self.status_lock:
            return bool(self.reload) and self.reload.get("state") in ("waiting", "running")

    def context_limits(self) -> dict:
        """The dashboard's Context size: the range it offers and the engine's measured cost of the current one."""
        info = dict(getattr(self.engine, "info", {}) or {})
        rng = models.context_range(self.trained_context, self.engine.max_context, str(info.get("engine_kind") or ""))
        with self.status_lock:
            reload = dict(self.reload) if self.reload else None
        # a streamed cache's RAM (KV streaming: maya-mm3's VRAM lines' kv_ram - every position's K / V in pinned RAM,
        # the engine's own count at this context) and the RAM free now: the dashboard scales the one against the other
        kv_ram = sum(int(p.get("kv_ram") or 0) for p in getattr(self.engine, "vram", None) or [])
        ram = {}
        if kv_ram:
            try:
                import psutil
                vm = psutil.virtual_memory()
                ram = {"ram_gb": round(vm.total / 2**30, 1), "ram_free_gb": round(vm.available / 2**30, 1)}
            except Exception:  # noqa: BLE001 - psutil is optional: no RAM figures, no RAM warning
                pass
        return {"context": self.engine.max_context, **rng,
                "kv_gb": info.get("kv_gb"), "kv_ctx": info.get("kv_ctx"),
                "kv_resident": info.get("kv_resident") or 0,
                "kv_ram_gb": round(kv_ram / 2**30, 3) if kv_ram else None, **ram,
                "vram_gb": info.get("vram_gb"), "vram_slots": info.get("vram_slots"), "reload": reload,
                "load_s": getattr(self.engine, "load_s", None)}   # (the engine's last load: what a reload takes here)

    def set_context(self, n: int) -> dict:
        """Reload the engine with an n-token context (the dashboard's Context size), on a thread: after the request in
        flight; new requests get a 503 meanwhile.  A start that fails (the context does not fit) puts the old one back;
        a good one is saved into the run config, so the next start keeps it."""
        gate = self.residency
        with gate.cv if gate else contextlib.nullcontext():
            if gate and gate.state not in ('ready', 'unloaded'):
                raise ValueError('the model is switching or loading; try again when it is done')
            if gate and gate.active:
                raise ValueError('the model has active requests or preparation; try again when it is idle')
            lim = self.context_limits()
            if not lim["min"] <= n <= lim["max"]:
                raise ValueError(f"the context must be between {lim['min']} and {lim['max']} tokens")
            with self.status_lock:
                if self.reload and self.reload.get("state") in ("waiting", "running"):
                    raise ValueError("the model is already reloading")
                self.reload = {"state": "waiting", "from": self.engine.max_context, "to": n, "started": time.time(),
                               "error": None}
                reload = dict(self.reload)
            identity = (self.engine, self.config_path)
            if gate:
                # Reserve before starting the thread: a concurrent swap must drain this
                # mutation just like a request, including the config write at its end.
                gate.active += 1
            try:
                threading.Thread(target=self._reload, args=(reload["from"], n, identity, gate), daemon=True).start()
            except BaseException:
                if gate:
                    gate.active -= 1
                    gate.cv.notify_all()
                with self.status_lock:
                    self.reload = None
                raise
        return reload

    def _restart_with(self, n: int):
        if hasattr(self.engine, "set_context"):
            with self._engine_start:
                # QUIT, not a kill: an engine writes what it keeps (its conversations) before the restart (PROTOCOL 1.1)
                proc = getattr(self.engine, "proc", None)
                if proc is not None and proc.poll() is not None:
                    pass                                     # (it has ended already: a failed start, nothing to QUIT)
                elif hasattr(self.engine, "close"):
                    self.engine.close()
                else:
                    self.engine.stop()
                self.engine.set_context(n)
                self.engine.restart()
        else:                                            # the mock engine: nothing to start
            time.sleep(float(os.environ.get("MAYA_MOCK_RELOAD_S", "2")))
            self.engine.max_context = n

    def _reload(self, old: int, n: int, identity=None, gate=None):
        try:
            self._reload_context(old, n, identity)
        finally:
            if gate:
                with gate.cv:
                    gate.active -= 1
                    gate.cv.notify_all()

    def _reload_context(self, old: int, n: int, identity=None):
        with self.fifo:                                  # the request in flight finishes first
            if identity is not None and (self.engine is not identity[0] or self.config_path != identity[1]):
                with self.status_lock:
                    self.reload.update(state='failed', error='the resident model changed before context reload',
                                       ended=time.time())
                return
            with self.status_lock:
                self.reload["state"] = "running"
            print(f"[maya] reloading the model with a {n}-token context (was {old}) ...", flush=True)
            err = None
            t0 = time.time()
            try:
                self._restart_with(n)
                self.engine.load_s = round(time.time() - t0, 1)
            except Exception as e:  # noqa: BLE001 - any failed start: put the old context back
                err = f"the engine did not start with a {n}-token context ({e})"
                print(f"[maya] {err}; starting it again with {old} ...", flush=True)
                try:
                    self._restart_with(old)
                except Exception as e2:  # noqa: BLE001
                    err += f"; starting again with {old} failed too ({e2}) - the next request tries once more"
            self._sync_engine_lifecycle()
            if err is None:
                self._save_context(n)
                print(f"[maya] the model runs with a {n}-token context now", flush=True)
            with self.status_lock:
                self.reload.update(state="failed" if err else "done", error=err, ended=time.time(),
                                   context=self.engine.max_context)

    def _save_context(self, n: int):
        """--max-context in the run config (its other keys as they are), so the next start keeps the new size."""
        if not self.config_path:
            return
        try:
            p = Path(self.config_path)
            cfg = json.loads(p.read_text(encoding="utf-8-sig"))
            inst = cfg.setdefault("installer", {})       # (the first change from the page: what the setup wrote first,
            if "as_set_up" not in inst:                  #  the Models page's Reset - as models.save keeps it)
                inst["as_set_up"] = models.settings_of(cfg)
            args = list(cfg.get("args") or [])
            if "--max-context" in args[:-1]:
                args[args.index("--max-context") + 1] = str(int(n))
            elif "--ctx" in args[:-1] and models.family(cfg) == "ling":   # (maya-ling's own name for it)
                args[args.index("--ctx") + 1] = str(int(n))
            else:
                args += ["--max-context", str(int(n))]
            cfg["args"] = args
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
            os.replace(tmp, p)
        except (OSError, ValueError) as e:
            print(f"[maya] could not save the new context in {self.config_path}: {e}", flush=True)

    def text_only(self) -> str | None:
        """GLM-5.3 (glm-dsa) has no vision tower at all: its name for the words of the attachments and the page ("...
        reads text only"); None for every other model (images there are a setup's or a setting's choice).  Hy4-Flash
        the same while its engine has no vision tower loaded (--vision off, a pack without one, or a card with no room
        for a picture beside the model)."""
        tpl = getattr(self, "template", None)
        if getattr(self, "vision", None) is None and getattr(tpl, "hy4", False):
            return HY4_TEXT_ONLY
        if getattr(self, "vision", None) is None and getattr(tpl, "glm_dsa", False) and not reads_images(tpl.source):
            return glm_dsa_product.LABEL
        return None

    @property
    def has_think_budget(self) -> bool:
        """The model closes its thinking with a token of its own (</think>) or, Inkling 2, with a segment's end."""
        return self.think_end_id is not None or (bool(getattr(self, "think_close_ids", None)) and
                                                 (getattr(self.engine, "info", None) or {}).get("think") == 1)

    def think_budget_info(self) -> dict:
        """The dashboard's Thinking budget: tokens (0 = no limit), whether this model has a think block at all; and
        GLM-5.3's for a request that asks for Max itself while the budget is the default ("max_level":
        think_budget_max, the most it gets - absent for every other model)."""
        top = getattr(self, "think_budget_max", 0)
        return {"budget": int(self.think_budget or 0), "supported": self.has_think_budget,
                "saved": bool(self.config_path), **({"max_level": top} if top else {})}

    @staticmethod
    def asked_max(sampling) -> bool:
        """GLM-5.3: the request asked for Max itself (the owner, 2026-11-07: its long thinking budget is for that ask
        only) - its own level (prepare: _think_max), not the shared Chat settings' (with_shared: _level_shared) nor a
        level the web chat was only left at (its strata_level_default).  The run config's level never sets _think_max."""
        s = sampling or {}
        return s.get("_think_max") is True and not s.get("_level_shared") and s.get("strata_level_default") is not True

    def set_think_budget(self, value) -> dict:
        """The dashboard's Thinking budget: 0 or 256..262144 tokens.  It applies from the next request (think_budget is
        read per request, no restart) and is saved into the run config - marked as the user's own, so a setup or a
        switch keeps it."""
        if not self.has_think_budget:
            raise ValueError("this model has no thinking budget")
        n = maya_quants.check_thinking_budget(value)
        self.think_budget = n
        self.think_budget_max = 0                   # (the user's own budget: every level, GLM-5.3's Max too)
        saved = False
        if self.config_path:
            p = Path(self.config_path)
            cfg = json.loads(p.read_text(encoding="utf-8-sig"))
            cfg["thinking_budget"] = n
            cfg.setdefault("installer", {})["thinking_budget_set"] = True
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
            os.replace(tmp, p)
            saved = True
        print(f"[maya] thinking budget: {n or 'no limit'}" + (" (saved)" if saved else ""), flush=True)
        return {"budget": n, "supported": True, "saved": saved}

    def port_info(self) -> dict:
        """The dashboard's Port: where the server listens, and whether a new port can apply at once (maya.py started
        this server and starts it again on the saved port) or only from the next start."""
        host, port = getattr(self, "listen", None) or ("127.0.0.1", None)
        return {"port": port, "host": host,
                "restarts": bool(os.environ.get("MAYA_RESTART_ON_UPDATE")) and _LISTEN_SOCK is None,
                "saved": bool(self.config_path) and _LISTEN_SOCK is None,
                "restarting": getattr(self, "port_restart", None)}

    def set_port(self, n: int) -> dict:
        """The dashboard's Port: n saved into the run config (and Maya's start scripts for it), then - when maya.py
        started this server - the server ends with RESTART_EXIT after the request in flight, and maya.py starts it again
        on n.  The port must be free on this server's address now (a busy one: an error, nothing saved)."""
        if _LISTEN_SOCK is not None:
            raise ValueError("this port is managed by systemd; change the socket unit instead")
        host, port = getattr(self, "listen", None) or ("127.0.0.1", None)
        if not 1024 <= n <= 65535:
            raise ValueError("the port must be a number from 1024 to 65535")
        if n == port:
            raise ValueError(f"Maya listens on {n} already")
        if not self.config_path:
            raise ValueError("this server runs without a config, so a port cannot be saved: start it with --port")
        if getattr(self, "port_restart", None):
            raise ValueError("Maya is already moving to another port")
        import socket
        try:
            with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind((host, n))
        except OSError as e:
            raise ValueError(f"port {n} is in use or not allowed here ({e.strerror or e})") from None
        self._save_port(n)
        restarts = bool(os.environ.get("MAYA_RESTART_ON_UPDATE"))
        if restarts:
            self.port_restart = n
            threading.Thread(target=self._restart_on_port, args=(n,), daemon=True).start()
        print(f"[maya] the port {n} is saved" + (": Maya starts again on it" if restarts else
              " - it applies from the next start"), flush=True)
        return {"port": n, "restarts": restarts}

    def _restart_on_port(self, n: int):
        time.sleep(0.5)                                  # (the answer to the page goes out first)
        with self.fifo:                                  # the request in flight finishes first
            print(f"[maya] starting again on port {n} ...", flush=True)
            self.close_for_restart()
            os._exit(RESTART_EXIT)

    def _save_port(self, n: int):
        """"port" in the run config, and --port in Maya's start scripts beside it that start this config (setup writes
        run-maya-<model>.bat / .sh with the port then chosen; a script would otherwise move it back)."""
        p = Path(self.config_path)
        cfg = json.loads(p.read_text(encoding="utf-8-sig"))
        cfg["port"] = int(n)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        os.replace(tmp, p)
        for script in list(p.parent.glob("run-*.bat")) + list(p.parent.glob("run-*.sh")):
            try:
                raw = script.read_bytes()                # (bytes: a .bat keeps its CR LF line ends)
                if p.name.encode() not in raw:
                    continue
                new = re.sub(rb"(--port\s+)\d+", lambda m: m.group(1) + str(int(n)).encode(), raw)
                if new != raw:
                    script.write_bytes(new)
            except OSError as e:
                print(f"[maya] could not change the port in {script.name}: {e}", flush=True)

    # -------------------------------------------------------------- the Models page (serve/models.py)
    def models_root(self) -> Path:
        """Where the configs are: beside this server's own (maya.py's folder)."""
        return Path(self.config_path).parent if self.config_path else ROOT

    def switch_info(self):
        g = self.residency
        if g is None:
            return None
        with g.cv:
            phase = ('draining' if g.load_started is None else 'cold_load' if g.cold else 'loading') if g.state == 'loading' else None
            info = {'state': g.state, 'target': g.target, 'phase': phase,
                    'elapsed_s': round(time.monotonic() - g.hold_started, 1) if phase else None,
                    'error': str(g.failure) if g.state == 'failed' else None,
                    'persistence_error': getattr(self, 'residency_persistence_error', None)}
        if phase and info['target']:
            info['target_model'] = models.read(self.models_root() / info['target']).get('model_name')
        return info

    def models_info(self) -> dict:
        """The configs the setup wrote, the running one marked, each with its engine settings; whether a switch or a
        change to the running one can start Maya again at once (maya.py started this server)."""
        out = models.listing(self.models_root(), self.config_path)
        out.update(can_switch_in_place=self.residency is not None, swap=self.switch_info(), restarts=bool(os.environ.get("MAYA_RESTART_ON_UPDATE")),
                   running=Path(self.config_path).name if self.config_path else None,
                   restarting=getattr(self, "model_restart", None),
                   deleted=getattr(self, "deleted", None),          # (the model running before, deleted at this start)
                   loaded=not hasattr(self.engine, "alive") or bool(self.engine.alive()),
                   can_unload=all(hasattr(self.engine, x) for x in ("close", "restart", "alive")),
                   pull=self.pull_slot().snapshot(),                # (the download running now, or the last one)
                   leftovers=models.leftovers(self.models_root()))
        return out

    def _model_path(self, name) -> Path:
        name = str(name or "")
        p = self.models_root() / name
        if (not re.fullmatch(r"maya-[^/\\]+\.json", name) or name.endswith(".shared-settings.json")
                or not p.is_file()):
            raise ValueError(f"no model config named {name!r} here")
        return p

    def _is_running(self, p: Path) -> bool:
        return bool(self.config_path) and p.resolve() == Path(self.config_path).resolve()

    def _restart_busy(self):
        if getattr(self, "model_restart", None) or getattr(self, "port_restart", None):
            raise ValueError("Maya is already starting again")
        if self.reloading() or self.updater.busy():
            raise ValueError("Maya is reloading or updating; try again when it is done")

    def model_settings(self, name, settings, dry_run: bool = False) -> dict:
        """The engine settings of the config `name` (the Models page): checked, and unless dry_run saved into it.  The
        running model's start Maya again with them (when maya.py started this server), after the request in flight;
        another model's apply when it is switched to.  dry_run: the command they make, nothing saved."""
        p = self._model_path(name)
        cfg = models.read(p)
        if not cfg:
            raise ValueError(f"{p.name}: not a config Maya can read")
        new = models.apply(cfg, settings)                 # (a ValueError: what is wrong, nothing saved)
        if dry_run:
            return {"command": models.command(new), "settings": models.shown_settings(new)}
        running = self._is_running(p)
        if running:
            self._restart_busy()
        out = models.save(p, settings)
        if running and "ablate" in settings:   # (refusal ablation's default: live - no restart, the engine has it)
            self.sampling_defaults = {k: v for k, v in self.sampling_defaults.items() if k != "ablate"}
            if models.ablate_default(new):
                self.sampling_defaults["ablate"] = True
        restarts = bool(running and out["changed"] and os.environ.get("MAYA_RESTART_ON_UPDATE"))
        if restarts:
            self._restart_into(p, "settings")
        print(f"[maya] {p.name}: engine settings saved" + (": Maya starts again with them" if restarts else
              " - they apply from its next start" if out["changed"] else " (nothing changed)"), flush=True)
        return {**out, "running": running, "restarts": restarts}

    def turbo_info(self) -> dict:
        """The Turbo button: whether it is on, what switching it on changes in the engine's settings, and whether this
        server can start the engine again by itself.  A server with no run config (--config) has only the request-level
        half: the page's greedy decoding, thinking and prompts."""
        restarts = bool(os.environ.get("MAYA_RESTART_ON_UPDATE"))
        if not self.config_path:
            return {"on": bool(getattr(self, "turbo_mem", False)), "engine": False, "plan": {}, "env": {},
                    "restarts": False, "family": None}
        cfg = models.read(Path(self.config_path))
        return {**models.turbo_info(cfg), "engine": True, "restarts": restarts,
                "restarting": getattr(self, "model_restart", None)}

    def set_turbo(self, on: bool) -> dict:
        """Turbo on or off.  The engine's part (models.turbo_enable / turbo_disable: the context, the expert skipping, the
        drafting, written into the run config) starts Maya again as a saved engine setting does, after the request in
        flight; nothing to restart where the engine already runs so (or without a run config)."""
        if not self.config_path:
            self.turbo_mem = bool(on)
            return self.turbo_info()
        p = Path(self.config_path)
        self._restart_busy()
        out = models.turbo_enable(p) if on else models.turbo_disable(p)
        restarts = bool(out["changed"] and os.environ.get("MAYA_RESTART_ON_UPDATE"))
        if restarts:
            self._restart_into(p, "settings")
        print(f"[maya] Turbo {'on' if on else 'off'}: {p.name}" + (": Maya starts again" if restarts else
              " - the engine settings apply from its next start" if out["changed"] else " (the engine needs no restart)"),
              flush=True)
        return {**self.turbo_info(), "restarting_now": restarts, "changed": out["changed"]}

    residency = None

    def enable_residency(self, args):
        self.launch = args
        self.residency = Residency(Path(self.config_path).name, self.swap_engine, self.fifo.capacity)

    def validate_load(self, p):
        if self.launch.engine == 'maya':
            engine_spawn_from_config(models.read(p), env={})

    def swap_engine(self, name):
        """Only called by the serialized worker, after HTTP preparation and generation drain."""
        import copy
        # A queued target can change after the HTTP preflight. Reject final planning errors
        # explicitly so the worker retains the still-usable resident and its capacities.
        try:
            p = self._model_path(name)
            cfg = models.read(p)
            a = copy.copy(self.launch)
            a.config = str(p)
            if a.gpu is not None:
                cfg['gpu'] = a.gpu
            if a.engine == 'maya':
                engine_spawn_from_config(cfg, env={})
            a.tokenizer = cfg.get('tokenizer') or 'missing'
        except Exception as exc:
            raise LoadRejected(str(exc)) from exc
        if self._is_running(p) and self.residency.failure is None:
            # A queued same-model load may drain behind a context reload that
            # already restored READY. Reuse that resident instead of replacing it.
            with self.fifo:
                self.ensure_engine()
            return self.fifo.capacity
        start = time.monotonic()
        with self.fifo, self._engine_start:
            if self.stopping:
                raise Unavailable('server stopping')
            try:
                prepared = prepare_runtime(a, cfg)
            except (Exception, SystemExit) as exc:
                raise LoadRejected(str(exc)) from exc
            print(f'[maya] swap: drained; closing {self.model} for {name}', flush=True)
            if self.vision:
                self.vision.close()
            proc = getattr(self.engine, 'proc', None)
            if (not self.unloaded or (proc is not None and proc.poll() is None)
                    or (hasattr(self.engine, 'alive') and self.engine.alive())):
                # An unload/ended flag is not proof of process exit. Never lose
                # ownership of a live outgoing child, including a failed restart.
                if hasattr(self.engine, 'close'):
                    self.engine.close()
                    if proc is not None:
                        proc.wait(timeout=20)
                    pid = getattr(proc, 'pid', None)
                    if pid:
                        wait_gpu_release(pid)
                self.unloaded = True
            fresh = build_runtime(a, cfg, prepared=prepared)
            # Listener policy, history, queues, jobs and locks belong to the server.
            fields = ('engine tok template model vision fit_max_tokens sampling_defaults default_effort '
                      'shared shared_path config_path savings model_dir pack_model_name model_label '
                      'trained_context lookup dspark idle_unload_s keep_alive_s stop_ids ds_user_id '
                      'ds_system_id ling_human_seq stop_texts think_budget think_budget_max think_end_id '
                      'think_open_id think_close_ids think_text_id eos_ids q4_turns q4_call_id literals '
                      'ablate_why loop_guard gpu_index gpu_indices backend ik2_hidden_think')
            self.__dict__.update({k: getattr(fresh, k, None) for k in fields.split()})
            # Lazy token tables, prompt memos and written slot hints belong to the old runtime.
            for k in ('_prompt_memo', '_lit_memo', '_ds_turn_spec', '_special_id_set', '_think_stops', '_written'):
                self.__dict__.pop(k, None)
            self.fifo.set_capacity(fresh.fifo.capacity)
            # Readers and static device maps are fixed when a sampler starts.
            # Retire the outgoing sampler (not its shared NVML reader process),
            # then bind the replacement engine's watchdog to this live service.
            tel = getattr(self, 'telemetry', None)
            if tel is not None:
                tel.stop()
                self.telemetry = None
            self.start_telemetry()
            self.unloaded = False
            self.last_request_at = time.time()  # #1529: don't immediately idle-unload a manual load
            self.residency_persistence_error = None
            try:
                models.remember_config(p)
            except Exception as exc:
                # READY is usable even if the atomic startup pointer could not be saved.
                # Retain both admission capacities; never tear down a healthy new engine.
                self.residency_persistence_error = (f'{p.name} is running, but its startup selection was not saved: '
                                                    f'{exc}; a restart may restore the last saved model')
                print(f'[maya] {self.residency_persistence_error}', flush=True)
            print(f'[maya] swap: {name} ready in {time.monotonic()-start:.3f}s', flush=True)
            self.finish_delete()
            return self.fifo.capacity

    def switch_model(self, name) -> dict:
        p = self._model_path(name)
        if self._is_running(p) and (not self.residency or self.residency.state == 'ready'):
            raise ValueError(f"{p.name} is the model running now")
        cfg = models.read(p)
        why = models.missing(cfg)                        # (maya.py would stop at it: no model would run)
        if why:
            raise ValueError(f"{p.name} cannot start: {why} - run the setup again to repair it")
        self._restart_busy()
        if models.own_defaults(p):                       # (its model's own sampling and level, as the setup writes)
            print(f"[maya] {p.name}: its model's own sampling and thinking level written into it", flush=True)
        os.utime(p)
        if self.residency:
            self.validate_load(p)
            self.residency.load(p.name)
            return {'to': p.name, 'model': cfg.get('model_name') or '', 'restarts': False, 'switching': True}
        restarts = bool(os.environ.get("MAYA_RESTART_ON_UPDATE"))
        if restarts:
            self._restart_into(p, "switch")
        print(f"[maya] {p.name} is the model to start" + (": Maya starts again with it" if restarts else
              " next (a start without --config picks it)"), flush=True)
        return {"to": p.name, "model": cfg.get("model_name") or "", "restarts": restarts}

    def delete_model(self, name, files: bool = False, dry_run: bool = False, then=None) -> dict:
        """The Models page's Delete: the config `name` off the list (models.delete), with `files` what its setup
        downloaded for it as well.  Not while Maya starts again.  The model running: Maya switches to `then` first, and
        the next server deletes it (models.DELETE_FILE) once the engine that ran from it is gone.  dry_run: what would
        go (models.delete_plan), nothing deleted."""
        p = self._model_path(name)
        running = self._is_running(p)
        if getattr(self, "model_restart", None):
            raise ValueError("Maya is starting again; try again when it is done")
        if dry_run:
            return {"file": p.name, "running": running, **models.delete_plan(self.models_root(), p)}
        if files and self.pull_slot().busy():            # (the download may be writing into the same folder)
            raise ValueError("a model is downloading; delete its files when it is done")
        if running:
            return self._delete_running(p, files, then)
        out = models.delete(self.models_root(), p, bool(files))
        print(f"[maya] {p.name} deleted" + (f", and its files ({out['freed'] / 2**30:.1f} GB)" if files else
              " (its files stay)"), flush=True)
        return out

    def _delete_running(self, p: Path, files: bool, then) -> dict:
        if not then:
            raise ValueError(f"{p.name} is the model running now: pick the model Maya switches to first")
        if not self.residency and not os.environ.get("MAYA_RESTART_ON_UPDATE"):
            raise ValueError("this server was not started by maya.sh or START-MAYA.bat, so it cannot switch to another "
                             f"model by itself: start another model, then delete {p.name}")
        if files:                                        # (checked now: the next server only reports)
            plan = models.delete_plan(self.models_root(), p)
            if not plan["ok"]:
                raise ValueError(plan["why"])
        cfg = models.read(p)                             # (its name, for the page once the config is gone)
        note = self.models_root() / models.DELETE_FILE
        note.write_text(json.dumps({"config": str(p.resolve()), "files": bool(files), "time": time.time(),
                                    "model": cfg.get("model_name") or "", "quant": models.quant_label(cfg, p)}),
                        encoding="utf-8")
        try:
            out = self.switch_model(then)                # (its checks: not this one, can start, not busy)
        except BaseException:
            note.unlink(missing_ok=True)
            raise
        print(f"[maya] {p.name} is deleted once {out['to']} runs" + (", with its files" if files else ""), flush=True)
        return {"deleting": p.name, "to": out["to"], "files": bool(files), "restarts": True}

    def finish_delete(self):
        """The model that ran before this start, deleted now that another one runs (the Models page deleted the
        running one: its note, models.DELETE_FILE, read once).  self.deleted says how it went, for the page."""
        note_path = self.models_root() / models.DELETE_FILE
        try:
            note = json.loads(note_path.read_text(encoding="utf-8"))
            note_path.unlink()
        except (OSError, ValueError):
            return
        p = Path(str(note.get("config") or ""))
        if time.time() - float(note.get("time") or 0) > 900 or not p.is_file() or p.parent != self.models_root():
            return                                       # (stale, gone already, or not one of these configs)
        if self._is_running(p):                          # (the switch did not happen: it runs again)
            self.deleted = {"file": p.name, "error": "it is the model running now", "time": time.time()}
            print(f"[maya] {p.name} not deleted: it is the model running now", flush=True)
            return
        try:
            out = models.delete(self.models_root(), p, bool(note.get("files")))
        except (OSError, ValueError) as e:
            self.deleted = {"file": p.name, "error": str(e), "time": time.time()}
            print(f"[maya] {p.name} not deleted: {e}", flush=True)
            return
        self.deleted = {**out, "model": note.get("model") or "", "quant": note.get("quant") or "", "time": time.time()}
        print(f"[maya] {p.name} deleted" + (f", and its files ({out['freed'] / 2**30:.1f} GB)" if out["files"] else
              " (its files stay)"), flush=True)

    def pull_slot(self):
        """The model download slot (serve/model_pull.py); MAYA_PULL_COMMAND (a JSON list with {model}) replaces the
        setup's command - a test hook."""
        if self.puller is None:
            def command(ident, cfg):
                hook = os.environ.get("MAYA_PULL_COMMAND")
                if not hook:
                    return model_pull.setup_command(ident, cfg)
                return [a.replace("{model}", ident) for a in json.loads(hook)]
            self.puller = model_pull.Puller(self.models_root(), command)
        return self.puller

    def pull_model(self, ident) -> dict:
        cfg = models.read(Path(self.config_path)) if self.config_path else None
        return self.pull_slot().start(ident, cfg).snapshot()

    def delete_installed(self, name) -> dict:
        """DELETE /api/delete and the Models page: the model's config and its own files (models.delete_plan
        never lists a file another config runs from).  Not the running model, not during a download."""
        p = model_api.find_config(self.models_root(), name)
        if p is None:
            raise KeyError(name)
        if self._is_running(p):
            raise ValueError(f"{p.name} is the model running now: load another model first")
        if self.pull_slot().busy():
            raise ValueError("a model is downloading; delete when it is done")
        return self.delete_model(p.name, True)

    def model_listing(self) -> list:
        return models.listing(self.models_root(), self.config_path)["models"]

    def expires_at(self):
        limit = self.idle_limit()
        return (self.last_request_at or self.started_at) + limit if limit else None

    def delete_leftover(self, path) -> dict:
        """The Models page's files no model uses: one deleted (models.delete_leftover)."""
        out = models.delete_leftover(self.models_root(), path)
        print(f"[maya] {out['deleted']} deleted ({out['freed'] / 2**30:.1f} GB): no model here used it", flush=True)
        return out

    def _restart_into(self, p: Path, why: str):
        _, port = getattr(self, "listen", None) or ("127.0.0.1", None)
        note = {"config": str(p.resolve()), "port": port, "why": why, "time": time.time()}
        (self.models_root() / models.SWITCH_FILE).write_text(json.dumps(note), encoding="utf-8")
        self.model_restart = {"to": p.name, "why": why, "started": time.time()}
        threading.Thread(target=self._restart_for_models, args=(p.name, why), daemon=True).start()

    def _restart_for_models(self, name: str, why: str):
        time.sleep(0.5)                                  # (the answer to the page goes out first)
        with self.fifo:                                  # the request in flight finishes first
            print(f"[maya] starting again with {name} ..." if why == "switch" else
                  f"[maya] starting again with {name}'s new engine settings ...", flush=True)
            self.close_for_restart()
            os._exit(RESTART_EXIT)

    def storage(self) -> dict | None:
        """The model's folder and the free space on its drive (About)."""
        if not self.model_dir:
            return None
        try:
            import shutil
            u = shutil.disk_usage(self.model_dir)
            return {"path": str(self.model_dir), "free": u.free, "total": u.total}
        except OSError:
            return None

    def report(self) -> str:
        """A plain-text report for an issue (the dashboard's Copy report): versions, this PC, the engine's facts, the
        run config without its secrets, and the engine log's telling lines."""
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, st = tel.get("now") or {}, tel.get("static") or {}
        gib = lambda b: f"{b / 2**30:.1f} GB" if isinstance(b, (int, float)) else "?"  # noqa: E731
        import platform
        out = [f"Project Maya {MAYA_VERSION or '?'} - report of {time.strftime('%Y-%m-%d %H:%M')}",
               f"System: {platform.platform()}, Python {platform.python_version()}",
               f"GPU: {st.get('gpu_name') or 'not readable'} ({gib(hw.get('gpu_mem_total'))} VRAM)",
               f"CPU: {st.get('cpu_name') or '?'}, {st.get('threads') or '?'} threads; RAM {gib(hw.get('ram_total'))}",
               f"Model: {self.model}" + (f" ({self.model_label})" if self.model_label else "") +
               f", context {self.engine.max_context}"]
        info = dict(getattr(self.engine, "info", {}) or {})
        if info:
            out.append("Engine: " + " ".join(f"{k}={v}" for k, v in sorted(info.items())))
        if self.config_path:
            try:
                cfg = json.loads(Path(self.config_path).read_text(encoding="utf-8-sig"))
                secret = re.compile(r"key|token|secret|password", re.I)
                env = {maya_names.shown(k): ("***" if secret.search(k) else v) for k, v in (cfg.get("env") or {}).items()}
                out.append(f"Config: {Path(self.config_path).name}: args {' '.join(map(str, cfg.get('args') or []))}; "
                           f"gpu {cfg.get('gpu')}; env {json.dumps(env)}")
            except (OSError, ValueError):
                pass
        log = getattr(self.engine, "log_path", None)
        if log:
            try:
                with open(log, "rb") as f:
                    f.seek(0, 2)
                    f.seek(max(0, f.tell() - (2 << 20)))
                    lines = f.read().decode("utf-8", "replace").splitlines()
                keep = [ln for ln in lines if REPORT_LINES.search(ln)]
                out += ["", f"Engine log ({log}), the telling lines of the last 2 MB:"] + keep[-150:]
            except OSError:
                pass
        return "\n".join(out) + "\n"

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            extra_amd, extra_nv = None, None
            if getattr(self.engine, "mixed_on", False):
                mcfg = getattr(self.engine, "mixed_cfg", None) or {}
                h_be = mcfg.get("helper_backend") or ("cuda" if getattr(self, "backend", None) == "hip" else "hip")
                h_gpu = int(mcfg.get("gpu", 0) or 0)
                if h_be == "hip":
                    extra_amd = [h_gpu]
                elif h_be == "cuda":
                    extra_nv = [h_gpu]
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=getattr(self, "backend", None) == "hip",
                                       intel=getattr(self, "backend", None) == "intel",
                                       extra_amd=extra_amd, extra_nv=extra_nv,
                                       busy=lambda: bool(self.active or self.status.get("busy") or self.status.get("queued")))
            if isinstance(self.engine, StrataEngine):
                self.engine.gpu_busy = self._gpu_busy     # the stall watchdog's third sign of work
        self.start_queue_watch()

    def touch_telemetry(self) -> None:
        """A request starts: the hardware sampler returns to its once-a-second pace now (an idle server samples slower)."""
        tel = getattr(self, "telemetry", None)
        if tel is not None:
            tel.touch()

    def start_queue_watch(self):
        """A queue that has stopped moving says so, every QUEUE_WARN_S, with what holds the engine and what is waiting:
        a FIFO place that is never given back (a request waiting on an engine line that never came, a place leaked by
        an error) makes every later request wait for ever, and until this line appeared nothing said anything - the
        server looked idle, the requests piled up, and none of them expired."""
        if getattr(self, "_queue_watch", None) is not None:
            return

        def loop():
            warned = 0.0
            while True:
                time.sleep(QUEUE_TICK_S)
                try:
                    oldest, waiting = self.fifo.oldest_wait(), self.fifo.waiting()
                except Exception:  # noqa: BLE001 - a diagnostic must never end the thread
                    continue
                if not waiting or oldest < QUEUE_WEDGED_S or time.monotonic() - warned < QUEUE_WARN_S:
                    continue
                warned = time.monotonic()
                with self.status_lock:
                    s = dict(self.status)
                    active = self.active
                doing = (f"a request is running ({s.get('phase') or 'working'}, {s.get('generated')} tokens so far)"
                         if s.get("busy") else "nothing is running")
                print(f"[maya] WARNING: {waiting} request(s) have waited for the engine for up to {oldest:.0f} s and "
                      f"{doing}; {self.fifo.held_by()}, {active} request(s) counted active. A request that holds the "
                      f"engine and waits on it for ever stops every request behind it - MAYA_REQUEST_QUIET_S / "
                      f"MAYA_DRAIN_S bound those waits, so this line is what a wedged FIFO would look like. "
                      f"Queue state: GET /status, /metrics (queued, active).", flush=True)

        self._queue_watch = threading.Thread(target=loop, daemon=True, name="strata-queue-watch")
        self._queue_watch.start()

    def _gpu_busy(self) -> bool:
        """Any of the engine's GPUs busier than STALL_GPU_BUSY in the telemetry's last sample (one a second)."""
        now = self.telemetry.now
        utils = [g.get("util") for g in now.get("gpus") or []] or [now.get("gpu_util")]
        return any(isinstance(u, (int, float)) and u > STALL_GPU_BUSY for u in utils)

    def _tok_s_locked(self, now):
        """status_lock held: aggregate decode tok/s over RATE_WINDOW_S across decoding requests, updating peak."""
        if not self.status.get("busy"):
            return 0.0
        rate = sum(r.tok_s(now) for r in self.current_requests)
        n = sum((r.samples[-1] if r.samples else r.base or (0, 0))[1] for r in self.current_requests)
        self._note_peak(rate, n, now)
        return rate

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds, summed over the requests decoding now.  0.0 while none is.
        Every reading is also the Monitor's live Decode figure, so one above the peak decode becomes the peak."""
        with self.status_lock:
            return self._tok_s_locked(time.time())

    def _note_peak(self, tok_s, tokens, when):
        """The Monitor's peak decode (status_lock held): the highest decode rate it has shown - a running answer's live
        rate or a finished answer's - rounded as shown (0.1 tok/s), once the answers hold PEAK_MIN_TOKENS tokens."""
        tok_s = round(tok_s or 0.0, 1)
        peak = self.totals.get("peak_decode")
        if tok_s > 0 and tokens >= PEAK_MIN_TOKENS and (peak is None or tok_s > peak["tok_s"]):
            self.totals["peak_decode"] = {"tok_s": tok_s, "tokens": tokens, "time": when}

    def _tok_s_mean_locked(self, now):
        if not self.status.get("busy"):
            return 0.0
        r = self.latest_request if self.latest_request in self.current_requests else None
        if r is None and self.current_requests:
            r = next((x for x in reversed(self.live_requests) if x in self.current_requests),
                     next(iter(self.current_requests)))
        if r is None or r.first_token is None:
            return 0.0
        return r.generated / max(RATE_MIN_SPAN_S, now - r.first_token)

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            return self._tok_s_mean_locked(time.time())

    def _sync_latest_locked(self):
        """status_lock held: keep latest_request and summary status on a still-active request when one ends or yields."""
        if self.latest_request is not None and self.latest_request.holding and self.latest_request in self.live_requests:
            return
        nxt = next((r for r in reversed(self.live_requests) if r.holding), None)
        self.latest_request = nxt
        if nxt is not None:
            self.status.update(phase=nxt.phase, prompt_tokens=nxt.prompt_tokens, generated=nxt.generated,
                               started=nxt.started if nxt.started is not None else self.status.get("started"),
                               max_tokens=nxt.max_tokens)

    def _prefill_tok_s_mean_locked(self):
        """status_lock held: (aggregate reading rate, any_reading).  Sums active readers' per-request rates and drops
        to (0.0, False) once nothing is reading so a finished reader never lingers while another request writes."""
        if not self.status.get("busy"):
            return 0.0, False
        reading = [r for r in self.live_requests if r.holding and r.first_token is None]
        if reading:
            rates = [r.prefill_tok_s_mean for r in reading if r.prefill_tok_s_mean is not None]
            if rates:
                return float(sum(rates)), True
            return getattr(self.engine, "prefill_tok_s_mean", None), True
        if not self.live_requests and self.latest_request not in self.current_requests:
            return getattr(self.engine, "prefill_tok_s_mean", None), True
        return 0.0, False

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            return self._prefill_tok_s_mean_locked()[0]

    PROMPT_HEAD_TOKENS, PROMPT_TAIL_TOKENS = 2048, 512
    PROMPT_HEAD_CHARS, PROMPT_TAIL_CHARS = 8192, 2048

    def _prompt_excerpt(self, ids):
        if not self.monitor_prompts:
            return None
        try:
            n = len(ids)
            if n <= self.PROMPT_HEAD_TOKENS + self.PROMPT_TAIL_TOKENS:
                text = self.tok.decode(list(ids))
                cap = self.PROMPT_HEAD_CHARS + self.PROMPT_TAIL_CHARS
                if len(text) <= cap:
                    return {'tokens': n, 'text': text, 'omitted': 0}
                return {'tokens': n, 'head': text[:self.PROMPT_HEAD_CHARS],
                        'tail': text[-self.PROMPT_TAIL_CHARS:], 'omitted': 0, 'text_truncated': True}
            head = self.tok.decode(list(ids[:self.PROMPT_HEAD_TOKENS]))
            tail = self.tok.decode(list(ids[-self.PROMPT_TAIL_TOKENS:]))
            return {'tokens': n, 'head': head[:self.PROMPT_HEAD_CHARS],
                    'tail': tail[-self.PROMPT_TAIL_CHARS:],
                    'text_truncated': len(head) > self.PROMPT_HEAD_CHARS or len(tail) > self.PROMPT_TAIL_CHARS,
                    'omitted': n - self.PROMPT_HEAD_TOKENS - self.PROMPT_TAIL_TOKENS}
        except Exception:
            return None  # Missing/broken decode must not change inference responses.

    def request_prompt(self, rid):
        """One exact live/history id; never reconstruct from the current engine or another row."""
        if not self.monitor_prompts or not rid.isascii() or not rid.isdecimal() or len(rid) > 20:
            return 404, {'error': 'prompt unavailable (retention is off or request not found)'}
        n = int(rid)
        with self.status_lock:
            for stat in self.live_requests:
                if stat.id == n:
                    prompt = stat.prompt_excerpt
                    break
            else:
                prompt = next((r.get('prompt') for r in self.history if r.get('id') == n), None)
        if prompt is None:
            gate = self.residency
            if gate is not None:
                with gate.cv:
                    if any(row['id'] == n for row, _, _ in gate.observed.values()):
                        return 200, {'id': n, 'state': 'model_queue'}
            return 404, {'error': 'prompt unavailable (not retained or history expired)'}
        return 200, {'id': n, 'prompt': prompt}

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        # Single consistent snapshot under status_lock (including per-request sliding-window rate updates).
        with self.status_lock:
            now = time.time()
            rate = self._tok_s_locked(now)              # (first: a live rate above the peak is the peak in `totals`)
            mean_rate = self._tok_s_mean_locked(now)
            prefill_rate, any_reading = self._prefill_tok_s_mean_locked()
            s = dict(self.status)
            hist = list(self.history)
            totals = dict(self.totals)
            guard = dict(self.loop_guard_counts, on=bool(self.loop_guard))   # (what the loop guard did since start)
            active = self.active
            writing = len(self.current_requests)        # (of the active ones, those past their prompt)
            spec_off = bool(self.current_requests) and all(r.spec_off for r in self.current_requests)
            live_rows = [self._live_request(r, now) for r in self.live_requests]
            latest_progress = (self.latest_request.progress
                               if self.latest_request is not None and self.latest_request.holding else None)
            reload = dict(self.reload) if self.reload else None
        progress = latest_progress if latest_progress is not None else getattr(self.engine, "progress", None)
        # generating while any answer is being written, not only while the latest request is: with --parallel the
        # requests come and go, and the single status used to switch between them (reading, writing, reading...)
        if s.get("busy"):
            state = "generating" if writing else "reading"
        else:
            state = "unloaded" if self.unloaded else "idle"
        live = {"state": state, "queued": s.get("queued", 0), "active": active,   # (answering at once: --parallel)
                "writing": writing, "spec_off": spec_off,   # (the request(s) running asked for no drafting)
                "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(rate, 1) if state == "generating" else None,
                "tok_s_mean": round(mean_rate, 1) if state == "generating" else None,
                "prefill_tok_s_mean": prefill_rate if any_reading else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress[0], progress[1]
        # the prompt the conversation cache already held (the Monitor's Context bar), from the engine's PP lines
        live["prompt_reused"] = progress[2] if s.get("busy") and progress and len(progress) > 2 else None
        # one entry per request in the server now (the Monitor's bars): each its own state - reading its prompt,
        # generating (with its phase) or queued for its turn - and its own figures; the single fields above follow the
        # latest request and switch between conversations when several answer at once
        live["requests"] = live_rows
        engine = {"model": self.model, "model_label": self.model_label, "max_context": self.engine.max_context,
                  "images": self.vision is not None,
                  "config": Path(self.config_path).name if self.config_path else None,
                  **dict(getattr(self.engine, "info", {}) or {}), "maya_version": MAYA_VERSION,
                  "trained_context": self.trained_context,
                  **({"dspark": self.dspark} if self.dspark is not None else {})}
        if engine.get("engine_kind") == "nemochonk":
            # READY reports the capacity of the running engine, including CLI overrides.
            engine["parallel"] = getattr(self.engine, "multi", 0) or 1
        # the drafters on (empty: drafting is off): the Monitor's Speculation says "off", or the draft acceptance
        engine["speculation"] = speculation_modes(engine, lookup=self.lookup)
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        # the GLM engine's expert tiers (STAT lines): the latest reading and the recent series for the sparklines
        tiers = None
        stat = getattr(self.engine, "stat", None)
        if stat:
            sh = list(getattr(self.engine, "stat_history", []) or [])
            tiers = {"now": stat, "history": {k: [s.get(k) for s in sh] for k in
                                              ("tok_s", "ms_tok", "vram_hit", "ram_fetch", "disk", "promo",
                                               "cpu", "ram", "disk_mb", "engram_ms")}}   # (the last four: DeepSeek's)
        hw = dict(tel["now"])
        cards = hw.pop("vram", None)                      # (each card's processes: for the GPU map only)
        queued = [r for r in live_rows if r['state'] == 'queued']
        inflight = [r for r in live_rows if r['state'] != 'queued']
        model_queued = 0
        if self.residency is not None:
            g = self.residency
            with g.cv:
                tick = time.monotonic()
                clocks = g.clocks(tick)
                load_phase = ('draining' if g.load_started is None else 'cold_load' if g.cold else 'loading') if g.state == 'loading' else None
                for row, since, clocks_at in g.observed.values():
                    queued.append({**row, "state": "model_queue", "waited_s": round(tick - since, 1),
                                   "load_phase": load_phase,
                                   "switch_s": round(clocks[0] - clocks_at[0], 3),
                                   "load_s": round(clocks[1] - clocks_at[1], 3)})
                    model_queued += 1
                if g.state == 'loading' and not s.get('busy'):
                    live['state'] = 'loading'
                    live['phase'] = load_phase
        live["queued"] += model_queued
        return {"engine": engine, "live": live, "swap": self.switch_info(), "tiers": tiers,
                "gpu_map": self._gpu_map(cards), "queued": queued, "inflight": inflight,
                "requests": [{k: v for k, v in r.items() if k != 'prompt'}
                             for r in hist[::-1][:None if all_requests else 12]],
                "requests_kept": len(hist), "totals": totals, "loop_guard": guard, "hardware": hw,
                "hardware_static":
                tel["static"], "history": tel["history"], "time": now, "reload": reload, "storage": self.storage(),
                "savings": self.savings.summary() if self.savings is not None else None}

    @staticmethod
    def _live_request(r: RequestStat, now: float) -> dict:
        """One live request's entry in /metrics' live.requests: its state - "reading" its prompt, "generating" (its
        phase: thinking, answering, a tool call) or "queued" for its turn (or between fair slices) - and its own
        figures: the prompt's progress, the tokens written, its decode rate and its time so far.  None where the
        engine has not said yet."""
        if not r.holding:
            state = "queued"
        elif r.first_token is None:
            state = "reading"
        else:
            state = "generating"
        pr = r.progress if isinstance(r.progress, (tuple, list)) and len(r.progress) >= 3 else None
        since = r.started if r.started is not None else r.arrived
        return {"id": r.id, "state": state, "phase": r.phase, "prompt_tokens": r.prompt_tokens,
                "api": r.api, "model": r.model, "switch_s": r.switch_s, "load_s": r.load_s,
                "output_tokens": r.generated, "decode_tok_s": round(r.tok_s(now), 1) if state == 'generating' else None,
                "waited_s": round(now - r.arrived, 1) if state == 'queued' and r.arrived is not None else None,
                "prompt_read": pr[0] if pr else None, "prompt_total": pr[1] if pr else None,
                "prompt_reused": pr[2] if pr else None,
                "prefill_tok_s_mean": r.prefill_tok_s_mean,
                "generated": r.generated, "max_tokens": r.max_tokens,
                "elapsed_s": round(now - since, 1) if since else None,
                "tok_s": round(r.tok_s(now), 1) if state == "generating" else None}

    def _gpu_map(self, cards):
        """What fills each GPU (serve/gpu_map.py): the engine's VRAM lines and NVML's cards, with the engine's and the
        vision encoder's processes told apart from other programs; None for an engine without VRAM lines."""
        report = getattr(self.engine, "vram", None)
        if not report:
            return None
        proc = getattr(self.engine, "proc", None)
        part = getattr(self.engine, "part", None)
        v = self.vision
        vproc = getattr(v, "proc", None) if v is not None else None
        lent = v is not None and getattr(v, "lend", None) is not None and (vproc is not None or getattr(v, "owed", False))
        listed = {pid for c in cards or [] for pid in c.get("procs") or {}}
        eng_pids = set(nvml_pids(proc.pid if proc is not None else None, listed) or ())
        if part is not None:
            eng_pids |= set(nvml_pids(part.pid, listed) or ())
        return gpu_map.view(report, cards, eng_pids or None,
                            nvml_pids(vproc.pid if vproc is not None else None, listed), lent)

    # the GLM engine's live STAT values (StrataEngine._parse_stat) exported as gauges: key -> help
    PROM_STAT = {"tok_s": "Decode rate over the running request, tokens/s",
                 "draft_rounds": "DSpark draft calls in the current decode interval (all requests with parallel serving)",
                 "draft_ms": "DSpark drafter measured host time in the current decode interval, ms",
                 "verify_ms": "DSpark verification forward measured host time in the current decode interval, ms",
                 "vram_hit": "Share of the routed experts found in VRAM (0..1)",
                 "ram_fetch": "Experts a token read from the RAM tier",
                 "disk": "Experts a token read from the SSD",
                 "promo": "Experts a token promoted into VRAM",
                 "cpu": "Experts a token computed on the CPU lane (DeepSeek)",
                 "disk_mb": "MB a token the storage read (DeepSeek, Linux)",
                 "engram_ms": "The n-gram memory's (Engram) read time a token, ms (DeepSeek)",
                 "eg_cache_rows": "Engram rows held in the host cache",
                 "eg_cache_cap": "Engram host cache capacity, rows",
                 "eg_cache_row_bytes": "Engram host cache payload bytes per row",
                 "eg_lookup_rows": "Consumer Engram row lookups since engine start",
                 "eg_lookup_hits": "Consumer Engram row lookups served without a file read since engine start",
                 "eg_lookup_reads": "Consumer Engram on-demand file reads since engine start (prefetch reads are separate)",
                 "slot_ram": "Parked DeepSeek conversations held in RAM",
                 "slot_disk": "Parked DeepSeek conversations held in the slot folder",
                 "slot_ram_bytes": "Parked DeepSeek conversation payload bytes in RAM",
                 "slot_ram_cap": "Parked DeepSeek conversation RAM budget, bytes; 0 means count-limited only",
                 "vram_used": "Expert slots in use in VRAM", "vram_slots": "Expert slots in VRAM",
                 "ram_used": "Expert slots in use in RAM", "ram_slots": "Expert slots in RAM"}
    PROM_STAT_COUNTERS = {"eg_lookup_rows", "eg_lookup_hits", "eg_lookup_reads"}
    # the DeepSeek engine's turns by how many answers shared them (--parallel's STAT, #1352): a round's tokens and time
    # by the answers in it, a prompt piece's by the answers beside it (0: read alone) - totals since the engine started
    PROM_TURNS = {"dec_tok": ("maya:decode_tokens_total", "Tokens written in rounds of that many answers", 1),
                  "dec_ms": ("maya:decode_seconds_total", "Time of the rounds of that many answers", 1000),
                  "pp_tok": ("maya:read_tokens_total", "Prompt tokens read with that many answers beside", 1),
                  "pp_ms": ("maya:read_seconds_total", "Time of the prompt pieces read with that many answers beside",
                            1000)}

    def prometheus(self) -> str:
        """GET /metrics/prometheus: the totals and what is running in Prometheus' text format, under llama-server's
        metric names (llamacpp:*) so its dashboards work unchanged; the requests and the engine's expert tiers as
        maya:*."""
        with self.status_lock:
            s, t, active = dict(self.status), dict(self.totals), self.active
            guard = dict(self.loop_guard_counts, storms=self.loop_guard_storms)
        stat = dict(getattr(self.engine, "stat", None) or {})
        prompt_n = t["prompt_tokens"] - t["reused"]               # what was read, as llama.cpp counts it
        prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the kept conversation already held",
             t["reused"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s",
             prompt_n / prompt_s if prompt_s else 0),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s",
             t["output_tokens"] / decode_s if decode_s else 0),
            ("llamacpp:requests_processing", "gauge", "Requests running", max(active, int(bool(s.get("busy"))))),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
            ("maya:requests_total", "counter", "Requests finished", t["requests"]),
            ("maya:decode_peak_tokens_seconds", "gauge",
             f"The fastest answer's generation throughput in tokens/s ({PEAK_MIN_TOKENS} tokens or more)",
             (t.get("peak_decode") or {}).get("tok_s") or 0),
            ("maya:engine_alive", "gauge", "1 while the engine process runs",
             int(self.engine.alive()) if hasattr(self.engine, "alive") else 1),
            ("maya:loop_guard_detected_total", "counter", "Loops the loop guard saw in answers", guard["detected"]),
            ("maya:loop_guard_penalised_total", "counter",
             "Loops broken by dropping the repeats and a short repetition penalty", guard["penalised"]),
            ("maya:loop_guard_thinking_closed_total", "counter", "Loops in the thinking that closed it",
             guard["thinking_closed"]),
            ("maya:loop_guard_stopped_total", "counter", "Answers the loop guard ended (a loop that came back)",
             guard["stopped"]),
            ("maya:loop_guard_tool_repeats_total", "counter",
             "Tool calls made again and again with the same result that got a note after them", guard["tool_repeats"]),
            ("maya:loop_guard_tool_blocked_total", "counter",
             "Tool calls the loop guard did not let out (made again after its notes)", guard["tool_blocked"]),
            ("maya:loop_guard_kept_going_total", "counter",
             "Answers that would have ended the turn with nothing in a conversation that repeats itself, kept going",
             guard["kept_going"]),
            ("maya:loop_guard_collapsed_total", "counter",
             "Prompts the loop guard left the model's repeats out of (a conversation that repeats itself)",
             guard["collapsed"]),
            ("maya:loop_guard_storms_total", "counter",
             "Word storms the fragment-storm detector saw in the thinking (Qwen4 at temperature 1.0)", guard["storms"]),
        ]
        rows += [(f"maya:{name}", "counter", help_, t[key]) for name, key, help_ in (
            ("drafts_offered_total", "drafts_offered", "Drafts verified (DSpark and prompt lookup)"),
            ("drafts_accepted_total", "drafts_accepted", "Drafts kept"),
            ("dspark_drafts_offered_total", "dspark_offered", "DSpark drafter's drafts verified"),
            ("dspark_drafts_accepted_total", "dspark_accepted", "DSpark drafter's drafts kept"),
            ("lookup_drafts_offered_total", "lookup_offered", "Prompt lookup's drafts verified"),
            ("lookup_drafts_accepted_total", "lookup_accepted", "Prompt lookup's drafts kept"),
            ("lookup_rounds_total", "lookup_rounds", "Prompt lookup rounds"),
        ) if t.get(key) is not None]
        rows += [(f"maya:engine_{k}", "counter" if k in self.PROM_STAT_COUNTERS else "gauge", h, stat[k])
                 for k, h in self.PROM_STAT.items()
                 if isinstance(stat.get(k), (int, float)) and not isinstance(stat.get(k), bool)]
        turns = sorted((name, int(n), v) for k, v in stat.items() for name, _, n in [k.rpartition("_")]
                       if name in self.PROM_TURNS and n.isdigit() and isinstance(v, (int, float)))
        for name, n, v in turns:
            metric, help_, unit = self.PROM_TURNS[name]
            rows.append((f'{metric}{{answers="{n}"}}', "counter", help_, v / unit))
        for category, values in (("cache", self.responses.stats()), ("jobs", self.response_jobs.stats())):
            gauges = {"entries", "blocks", "bytes", "inflight_bytes", "peak_inflight_bytes", "max_entries",
                      "max_bytes", "ttl_s", "records", "running", "queued", "event_bytes", "readers"}
            rows += [(f"maya:responses_{category}_{key}", "gauge" if key in gauges else "counter",
                      f"Responses {category} {key}", value) for key, value in values.items()]
        out, said = [], set()
        for name, kind, help_, value in rows:   # (a labelled metric's HELP and TYPE once, before its first series)
            base = name.split("{", 1)[0]
            if base not in said:
                said.add(base)
                out.append(f"# HELP {base} {help_}\n# TYPE {base} {kind}\n")
            out.append(f"{name} {value}\n")
        return "".join(out)

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
            active = self.active
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}
        places = max(1, int(getattr(self.engine, "multi", 0) or 0))   # requests the engine answers at once

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.engine.max_context
        images = self.vision is not None
        return {
            "service": "maya", "model": self.model,
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            "concurrency": {"serving": places, "requested": places},   # more than that wait their turn
            "dialects": ["/v1/chat/completions", "/v1/responses", "/v1/messages"],
            "responses": {"cache": self.responses.stats(), "jobs": self.response_jobs.stats(),
                          "structured_outputs": {"mode": "validate-before-publish", "schema_draft": "2020-12",
                                                 "constrained_decoding": False}},
            "vision": {"enabled": images, "available": images,
                       "error": None if images or (getattr(self.engine, "info", {}) or {}).get("vision") != "off"
                       else "the model's vision tower did not load (the server's log says why)"},
            # (a Windows APU: Windows' commit - the page file - kept experts off the GPU; either engine's NOTE says so)
            "memory_note": (lambda i: None if not i.get("gpu_commit_capped_gb") else
                            f"{i['gpu_commit_capped_gb']} GB of experts stay off the GPU: Windows' page file is too small; "
                            f"a page file of {i.get('pagefile_hint_gb')} GB keeps them on the GPU")(
                                getattr(self.engine, "info", {}) or {}),
            "activity": {"requests": totals["requests"] + max(int(busy), active),
                         "in_flight": max(int(busy), active) + int(s.get("queued") or 0),
                         # the FIFO's state: a queue whose first waiter is old while nothing runs is stuck, not busy
                         "queue": {"waiting": int(s.get("queued") or 0),
                                   "first_waited_s": round(self.fifo.oldest_wait(), 1),
                                   "places": self.fifo.capacity},
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def _call_openings(self, tools) -> list[list[int]] | None:
        """Inkling 2, a call to any tool: each tool's name and the call's segment as the model writes them after
        <|message_model|> (GEN's starts=, the engine's choice among them); None where the engine does not read it."""
        if (getattr(self.engine, "info", None) or {}).get("starts") != 1:
            return None
        seg = (getattr(self.tok, "special_tokens", None) or {}).get("<|content_invoke_tool_json|>")
        names = [t.get("name") for t in tools or [] if isinstance(t, dict) and t.get("name")]
        if seg is None or not names:
            return None
        return [self.tok.encode(n) + [seg] for n in names]

    def _think_after(self, tools) -> list[list[int]] | None:
        """Inkling 2, what may follow its thinking when the budget closes it (GEN's starts=, the engine's pick among
        them): its text segment, or a call to any of the request's tools - so a request with tools is still free to
        call one.  None with no tools (the text segment follows the close as it is) or where the engine does not read
        starts= - it too gets the text segment."""
        if not self.think_close_ids or not tools:
            return None
        calls = self._call_openings(tools)
        return [[self.think_text_id]] + calls if calls else None

    def prepare(self, messages, tools, kwargs, max_new=None, cancel=None, guard=None):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context.  A tool_choice that requires a call ("_force_tool": "" any, else the tool's name)
        starts the answer with the call's opening, thinking off; that text goes back in kwargs["_prefill"] for run().
        With the loop guard (`guard`, else the server's) a tool call the model keeps making with the same result gets
        a note after that result (_tool_repeat); one it made again after TOOL_NUDGES such notes is blocked in this
        answer (kwargs["_blocked"] for run(), _block_suffixes); and in a conversation that repeats itself an answer
        may not end the turn short (kwargs["_blocked"]["_keep"], _keep_suffix)."""
        on = self.loop_guard if guard is None else guard
        blocked = loop_guard.tool_blocked(messages) if on else {}
        looping = bool(blocked) or bool(on and loop_guard.echoes(messages))
        asked = messages                            # (the request's own, before the prompt leaves anything out)
        if on:
            noted = self._tool_repeat(messages)
            if blocked and len(noted) == len(messages) and messages and messages[-1].get("role") == "user" \
                    and loop_guard.go_on(messages[-1]):     # "continue": which calls stay blocked, said at once
                noted = messages + [{"role": "user", "content": loop_guard.blocked_note(blocked)}]
            messages = self._collapse(messages) + noted[len(messages):]
        given, force = kwargs, kwargs.get("_force_tool")
        kwargs = {k: v for k, v in kwargs.items() if k != "_force_tool"}
        if force is not None and tools:
            kwargs["enable_thinking"] = False
            if getattr(self.template, "qwen4", False):   # (its template refuses an effort beside thinking off)
                kwargs.pop("reasoning_effort", None)
                kwargs.pop("effort_name", None)
        own_level = kwargs.get("reasoning_effort")  # (the request's own level, before the run config's below)
        if self.default_effort and "reasoning_effort" not in kwargs and "enable_thinking" not in kwargs:
            kwargs = {**kwargs, **(deepseek_effort_kwargs(self.default_effort) if getattr(self.template, "deepseek", False)
                                  else effort_kwargs(self.default_effort))}   # the run config's thinking level
        if getattr(self.template, "glm_dsa", False):
            # GLM-5.3: the request asks for Max itself - its own level, not the run config's and not "auto" (the model's
            # default) - and its prompt is rendered at Max: run() may give it the long budget (think_budget_max,
            # asked_max).  It goes to run() with the request, as _think_resume does
            given["_think_max"] = True if own_level == "max" and self.template.think_level(kwargs) == "max" else None
        prefill, starts = "", None
        if force is not None and tools:
            # GLM's form opens with the tool's name, Qwen's with <function=NAME>, DeepSeek's DSML with its calls block
            glm_calls = "<arg_key>" in self.template.source
            if getattr(self.template, "deepseek", False):
                prefill = "\n\n<｜DSML｜ calls>\n" + (f'<｜DSML｜ invoke name="{force}">\n' if force else "")
            elif getattr(self.template, "minimax", False):
                prefill = MINIMAX_NS + "<tool_call>\n" + (MINIMAX_NS + f'<invoke name="{force}">' if force else "")
            elif getattr(self.template, "inkling", False):
                # Inkling 2: a call is a model message of its own, <|message_model|>NAME<|content_invoke_tool_json|>
                # {"name": .., "args": ..}: the prompt opens it; the parser reads it through InklingRewriter
                prefill = "<|message_model|>" + (force + "<|content_invoke_tool_json|>" if force else "")
                if not force:
                    # any tool: the name comes first, so the prompt cannot open "a call" - only the model's message,
                    # which the model may still go on with in words.  Where the engine reads starts= (maya-ik2), the
                    # message opens with one of the tools' names and the call's segment, as the model picks
                    starts = self._call_openings(tools)
            elif getattr(self.template, "nemochonk", False):
                prefill = "[TOOL_CALLS]" + (f"{force}[ARGS]" if force else "")
            else:
                prefill = CALL_START + (force if glm_calls else "\n" + (f"<function={force}>\n" if force else ""))
        if not prefill and not tools and getattr(self.template, "inkling", False) and \
                kwargs.get("effort_name") != "minimal" and \
                (kwargs.get("enable_thinking") is False or kwargs.get("reasoning_effort") == "none"):
            # Inkling 2 has no switch for its thinking, only its effort level - and at the lowest ("none": 0.0) it
            # still thinks a little.  With thinking off the prompt opens the answer's text segment itself, as the
            # template writes an earlier turn that had no reasoning.  (With tools the turn is left to the model: its
            # first segment may be a call.)
            kwargs = {**kwargs, "enable_thinking": False}
            prefill = IK2_TEXT_PREFILL   # (a note of its reasoning there and a second message: run() reads it so)
            if self.ik2_hidden_think and media_of(messages):
                # Inkling 2 Small, a picture: at that level the model still reasons first - and with its text segment
                # opened, it wrote that reasoning as the answer's text, then a second text message with the answer
                # ("The user is asking ... I should answer directly.The word written is ...").  The prompt opens its
                # thinking segment instead, as with thinking on, and run() keeps that reasoning out of the answer.
                # (Text requests, and Mini: as before.)
                prefill = IK2_HIDDEN_THINK
        given["_prefill"] = prefill
        given["_starts"] = starts
        given["_think_after"] = self._think_after(tools) if not prefill else None
        if prefill and getattr(self.template, "hy4", False):
            # Hy4-flash: GLM's form under its own suffixed tags, inside its <tool_calls:..> wrapper.  The prompt gets
            # the opening as its template writes it; the parser reads it in GLM's spelling, as it reads the answer
            given["_prefill"], prefill = CALL_START + (force or ""), self.template.hy4_call_open(force)
        given["_blocked"] = self._block_suffixes(blocked, tools, kwargs) if blocked and force is None else None
        if looping and tools and force is None and not loop_guard.answers_user(asked):   # (an answer to the user ends)
            keep = self._keep_suffix(tools, kwargs)
            if keep is not None:                     # (+ what the model said before: stops_short's `seen`)
                given["_blocked"] = {**(given["_blocked"] or {}), "_keep": keep + (loop_guard.said_before(asked),)}
        if getattr(self.template, "hy4", False) and getattr(self, "vision", None) is None:
            messages = hy4_tool_pictures_noted(messages)   # (a tool result's picture: a text note, not a 400)
        media = media_of(messages)
        if (isinstance(self.vision, ENGINE_VISION) or getattr(self.template, "nemochonk", False)) and \
                any(kind == "video" for kind, _ in media):
            # the engines' own vision towers (DeepSeek, MiniMax, Hy4, Qwen4, NemoChonk) read pictures only: check
            # before render_ids() so a template that only knows image chunks does not raise a Jinja TemplateError first
            raise ValueError(("Ling-3.2-air" if isinstance(self.vision, ling_vision.Vision) else
                              "Hy4-flash" if isinstance(self.vision, hy4_vision.Vision) else
                              "MiniMax-M3.1" if isinstance(self.vision, mm3_vision.Vision) else
                              "Qwen4" if isinstance(self.vision, qwen4moe_vision.Vision) else
                              "NemoChonk" if (isinstance(self.vision, nemochonk_vision.Vision)
                                              or getattr(self.template, "nemochonk", False)) else
                              "DeepSeek-V4.1-Flash")
                             + " reads pictures, not videos")
        ids = self._as_written(self.render_ids(messages, tools, kwargs, prefill))   # (Qwen3.x / Hy4: the model's own ids)
        self.embeddings.path = None
        if media and self.text_only() and getattr(self.template, "glm_dsa", False) and \
                not media_of([m for m in messages if m.get("role") != "tool"]):
            # GLM-5.3 (glm-dsa, text only): pictures in tool results alone (an agent read an image file, a tool took a
            # screenshot) - its template already wrote its own note in their place ("You are unable to process this
            # image ..."), so the agent's turn goes on instead of failing every retry; a user's picture is the 400 below
            media = []
        images = (deepseek_images(messages) if getattr(self.template, "deepseek", False)
                  else [src for kind, src in media if kind == "image"])
        if images and isinstance(self.vision, ENGINE_VISION):
            # DeepSeek: the engine encodes the pictures itself; each placeholder the template wrote (user text's are
            # plain text, see render_ids) becomes its picture's span, the resized pixels go in the GENI file
            pics = []
            for src in images:
                if cancel is not None and cancel.is_set():
                    raise ValueError("image preparation was cancelled")
                pics.append(self.vision.picture(src))
            if cancel is not None and cancel.is_set():
                raise ValueError("image preparation was cancelled")
            ids, starts = self.vision.expand(ids, pics)
            self.embeddings.path = self.vision.write(self.vision.dir / f"req-{uuid.uuid4().hex[:12]}.dsi", pics,
                                                     starts)
        elif media:
            if self.vision is None and getattr(self.template, "glm_dsa", False) and not reads_images(self.template.source):
                # GLM-5.3 (glm-dsa) has no vision tower: say so plainly - there is no encoder to choose
                raise ValueError(f"{self.model} reads text only, so it cannot read images: send the request without "
                                 "the image parts (describe the picture in text instead)")
            if self.vision is None and getattr(self.template, "hy4", False):
                # Hy4-Flash with no vision tower loaded (--vision off, a pack without the mmproj file, or a card with
                # no room for a picture beside the model: the engine's start says which)
                raise ValueError(f"{HY4_TEXT_ONLY} reads text only (Images on the Models page turns them on where "
                                 "the card has room for a picture beside the model), so it cannot read images or "
                                 "videos: send the request without them (describe the picture in text instead)")
            inkling = getattr(self.template, "inkling", False)
            if self.vision is None and inkling:
                # Inkling 2: maya-ik2 has no vision tower of its own (the GGUF leaves it out); with a "vision" entry in
                # the config the image encoder (maya-vision and unsloth's mmproj) reads the pictures
                raise ValueError(f"{self.model} on maya-ik2 reads text only without the image encoder (a \"vision\" "
                                 "entry in its config: maya-vision and the model's mmproj file), so it cannot read "
                                 "images or videos: send the request without them (describe the picture in text "
                                 "instead)")
            if inkling and any(kind == "video" for kind, _ in media):
                raise ValueError(f"{self.model} reads pictures, not videos")
            if self.vision is None:
                raise ValueError("this server was started without the vision encoder (run setup again and choose "
                                 "'vision'), so it cannot read images or videos")
            # the template's media markers: GLM-5.3 writes <|begin_of_image|><|image|><|end_of_image|> and
            # <|begin_of_video|><|video|><|end_of_video|>, Qwen <|vision_start|><|image_pad|><|vision_end|> and
            # <|vision_start|><|video_pad|><|vision_end|>
            glm = "<|begin_of_image|>" in self.template.source
            image_pad, image_start = ("<|image|>", "<|begin_of_image|>") if glm else (IMAGE_PAD, VISION_START)
            video_pad, video_start = ("<|video|>", "<|begin_of_video|>") if glm else ("<|video_pad|>", VISION_START)
            if inkling:
                # Inkling 2 writes <|content_image|><|unused_200054|><|end_message|>: the one placeholder becomes the
                # picture's image tokens (each takes one of the encoder's rows); pictures only
                image_pad, image_start = "<|unused_200054|>", "<|content_image|>"
            pad = self.tok.encode(image_pad, parse_special=True)[0]
            start = self.tok.encode(image_start, parse_special=True)[0]
            vp = vstart = iend = None
            if not inkling:
                vp = self.tok.encode(video_pad, parse_special=True)[0]
                vstart = self.tok.encode(video_start, parse_special=True)[0]
                # every frame is an independent image: the image's own begin / end markers around its pads
                iend = self.tok.encode("<|end_of_image|>" if glm else "<|vision_end|>", parse_special=True)[0]
            frame = (start, pad, iend)
            # Encode only while the engine is idle: the engine and the image encoder (a separate process) must not
            # run on the GPU at the same time - an encode during a running request left that request stuck at
            # "reading the prompt" with CPU and GPU busy, for good (reproduced).  So encoding takes its turn in the
            # same FIFO as the requests.
            with self._turn([False, False], cancel, units=None):
                if cancel is not None and cancel.is_set():
                    raise ValueError("image preparation was cancelled")
                self.ensure_engine()                     # (the encoder borrows the engine's memory: it must run)
                self.engine_for("has pictures")          # (two GPUs: pictures are read on the AMD GPU alone)
                with self.vision.active():
                    enc = []
                    combined = self.vision.dir / f"req-{uuid.uuid4().hex[:12]}.sve"
                    try:
                        with open(combined, "wb") as target:
                            for kind, src in media:
                                if cancel is not None and cancel.is_set():
                                    raise ValueError("image preparation was cancelled")
                                item = self.vision.encode(src) if kind == "image" else self.vision.encode_video(src)
                                enc.append((kind, item))
                                # Own the bytes before the next encode can evict this cache entry. active()
                                # holds the encoder lock, so another preparation cannot evict it mid-copy.
                                with open(item[0], "rb") as source:
                                    shutil.copyfileobj(source, target)
                    except OSError as e:
                        combined.unlink(missing_ok=True)
                        raise BadBody(503, "vision embeddings could not be prepared. Retry the request.") from e
                    except BaseException:
                        combined.unlink(missing_ok=True)
                        raise
                if cancel is not None and cancel.is_set():
                    combined.unlink(missing_ok=True)
                    raise ValueError("image preparation was cancelled")
            literal = self.tok.encode(image_pad, parse_special=False)
            encoded = [e for kind, e in enc if kind == "image"]
            # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
            # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
            # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
            out, k = [], 0
            for j, t in enumerate(ids):
                if t == pad and j > 0 and ids[j - 1] == start and k < len(encoded):
                    out += [pad] * encoded[k][1]
                    k += 1
                elif t == pad:
                    out += literal
                else:
                    out.append(t)
            if k != len(encoded):
                combined.unlink(missing_ok=True)
                raise ValueError("the prompt and its images do not match")
            ids = out
            # each <|video|> marker -> its frames, every frame an independent image wrapped in the image's own
            # markers (GLM-5.3 reads a video as a row of pictures; no timestamp text between the frames)
            videos = [e for kind, e in enc if kind == "video"]
            if videos:
                vliteral = self.tok.encode(video_pad, parse_special=False)
                out, k = [], 0
                for j, t in enumerate(ids):
                    if t == vp and j > 0 and ids[j - 1] == vstart and k < len(videos):
                        for n in videos[k][1]:
                            out += [frame[0]] + [pad] * n + [frame[2]]
                        k += 1
                    elif t == vp:
                        out += vliteral
                    else:
                        out.append(t)
                if k != len(videos):
                    combined.unlink(missing_ok=True)
                    raise ValueError("the prompt and its videos do not match")
                ids = out
            self.embeddings.path = combined
        if self.engine.max_context <= 0:   # (a reload / /models/load: wait for an in-flight start instead of 503)
            while self.engine.max_context <= 0:
                if cancel is not None and cancel.is_set():
                    raise BadBody(499, "request cancelled while model was starting")
                if self._engine_start.acquire(timeout=0.5):
                    self._engine_start.release()
                    break
        if self.engine.max_context <= 0:
            raise BadBody(503, "the model is starting; try again in a moment")
        room = self.engine.max_context - CTX_SLACK - len(ids)
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                raise ContextOverflow(f"maximum context length is {self.engine.max_context} tokens; prompt "
                                      f"({len(ids)} tokens) leaves no room to answer in the context; requests are "
                                      "never truncated")
            max_new = room
        elif max_new > room:
            if not self.fit_max_tokens:
                raise ContextOverflow(f"maximum context length is {self.engine.max_context} tokens; prompt "
                                      f"({len(ids)} tokens) + max tokens ({max_new}) exceeds the context; requests "
                                      "are never truncated")
            max_new = max(1, room)          # --fit-max-tokens: a shorter completion beats a 400
        # (Inkling 2's hidden thinking: the answer starts in the reasoning, as with thinking on - run() hides it)
        thinking = kwargs.get("enable_thinking", True) is not False or given.get("_prefill") == IK2_HIDDEN_THINK
        if thinking and self.think_end_id is not None:
            # (the engine ends at its EOS token: a marker the model quotes inside its thinking would end the turn
            # there - run() goes on from the quote with THINK_NOTE, if the template opens the next thinking)
            resume = self._keep_suffix(tools, kwargs, THINK_NOTE)
            if resume is not None and resume[1]:
                given["_think_resume"] = resume
        return ids, thinking, max_new

    def chat_prompt(self, req: dict):
        """A chat request's template messages, tools and kwargs as prepare() gets them (the run config's thinking
        level included), for measuring its prompt without running it."""
        messages, tools, kw = openai_to_messages(req, deepseek=getattr(self.template, "deepseek", False), glm_dsa=getattr(self.template, "glm_dsa", False), inkling=getattr(self.template, "inkling", False),
                                                 qwen4=getattr(self.template, "qwen4", False),
                                                 nemochonk=getattr(self.template, "nemochonk", False))
        kw = {k: v for k, v in kw.items() if k != "_force_tool"}
        if req.get("strata_mcp") is True and self.mcp is not None:
            own = {t.get("name") for t in tools or []}
            tools = (tools or []) + self.mcp.template_tools(exclude=own) or None
        if self.default_effort and "reasoning_effort" not in kw and "enable_thinking" not in kw:
            kw = {**kw, **(deepseek_effort_kwargs(self.default_effort) if getattr(self.template, "deepseek", False)
                                  else effort_kwargs(self.default_effort))}
        return messages, tools, kw

    def tokenize(self, req: dict) -> dict:
        """POST /tokenize (llama.cpp's and vLLM's): the ids of `content` (llama.cpp's name) or `prompt` (vLLM's), or
        of a chat request's whole prompt (`messages`, with its `tools`: chat_prompt, as /api/tokens counts it - a
        picture as its marker).  A special token's text in the text is that token unless parse_special is false;
        add_special (or add_special_tokens) puts the tokenizer's BOS first."""
        if "messages" in req:
            messages, tools, kw = self.chat_prompt(req)
            ids = self.render_ids(messages, tools, kw)
        else:
            text = req.get("content", req.get("prompt"))
            if not isinstance(text, str):
                raise ValueError("tokenize needs content (or prompt) as a string, or messages")
            ids = self.tok.encode(text, parse_special=req.get("parse_special", True) is not False)
            bos = (getattr(self.tok, "special_ids", None) or {}).get("bos")
            if (req.get("add_special") or req.get("add_special_tokens")) and bos is not None:
                ids = [bos] + ids
        return {"tokens": ids, "count": len(ids), "max_model_len": self.engine.max_context}

    def detokenize(self, req: dict) -> dict:
        """POST /detokenize: the text of `tokens`, as `content` (llama.cpp's name) and `prompt` (vLLM's)."""
        ids = req.get("tokens")
        if not isinstance(ids, list) or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids):
            raise ValueError("detokenize needs tokens as a list of token ids")
        text = self.tok.decode(ids)
        return {"content": text, "prompt": text}

    def count_tokens(self, req: dict) -> dict:
        """POST /api/tokens: how many tokens this chat request's prompt takes - the same template, thinking level,
        tools and tokenizer as prepare(), with nothing run (no image encoder: a picture or a video counts as its
        marker, so the count is approximate then).  The web app's context meter."""
        messages, tools, kw = self.chat_prompt(req)
        if getattr(self.template, "deepseek", False) or isinstance(self.vision, (mm3_vision.Vision,
                                                                               qwen4moe_vision.Vision,
                                                                               nemochonk_vision.Vision)):
            # (DeepSeek, MiniMax, Qwen4: the engine's own vision tower - a picture's span is its resize's)
            sources = (deepseek_images(messages) if getattr(self.template, "deepseek", False)
                       else [src for kind, src in media_of(messages) if kind == "image"])
            n, approximate = len(self.render_ids(messages, tools, kw)), bool(sources)
            if sources and isinstance(self.vision, ENGINE_VISION):
                try:
                    n += sum(self.vision.picture(src).tokens - 1 for src in sources)
                    approximate = False
                except (ValueError, OSError):
                    pass
            return {"tokens": n, "images": len(sources), "approximate": approximate,
                    "max_context": self.engine.max_context}
        media = media_of(messages)
        return {"tokens": len(self.render_ids(messages, tools, kw)), "images": len(media),
                "approximate": bool(media), "max_context": self.engine.max_context}

    @staticmethod
    def _say_malformed(parser):
        """A tool call the parser could not read (it went out as text, or as an incomplete call: OutputParser): the
        whole body in the server window (#613)."""
        while parser.malformed:
            body = parser.malformed.pop(0)
            print(f"[maya] a malformed tool call, sent on as written instead of failing the answer "
                  f"({len(body)} characters): {body!r}", flush=True)
        while getattr(parser, "implied", None):
            print(f"[maya] {parser.implied.pop(0)}", flush=True)

    def _note(self, n, evs, stat):
        with self.status_lock:
            s = self.status
            s["generated"] = n
            stat.generated = n
            now = time.time()
            if stat.first_token is None:
                stat.first_token = now
                self.current_requests.add(stat)
            stat.note(now, n)                           # this request's window over the last RATE_WINDOW_S
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = stat.phase = "thinking"
                elif ev.kind == "content":
                    s["phase"] = stat.phase = "answering"
                elif ev.kind == "tool_start":
                    s["phase"] = stat.phase = f"writing a tool call: {ev.call.name}"
                    s["tool"] = ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = stat.phase = "tool call complete"
                s["tail"] = (s["tail"] + (ev.text or ""))[-600:]

    def _progress(self, last_print, every=1.0, stat=None):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            if stat is not None:
                started = stat.started if stat.started is not None else now
                prompt_tokens = stat.prompt_tokens
                max_tokens = stat.max_tokens
                phase = stat.phase
                generated = stat.generated
                first_token = stat.first_token
            else:
                s = self.status
                r = self.latest_request if self.latest_request in self.current_requests else None
                started = s.get("started", now)
                prompt_tokens = s.get("prompt_tokens", 0)
                max_tokens = s.get("max_tokens")
                phase = s.get("phase", "reading the prompt")
                generated = r.generated if r is not None else s.get("generated", 0)
                first_token = r.first_token if r is not None else None
        el = now - started
        if first_token is None:
            own = getattr(self.engine, "own_progress", None)
            pr = own() if stat is not None and callable(own) else getattr(self.engine, "progress", None)
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{prompt_tokens:,}"   # as read (#29)
            print(f"[maya] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
        else:
            rate = generated / max(RATE_MIN_SPAN_S, now - first_token)
            print(f"[maya] {phase}: {generated} of max {max_tokens} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    @contextlib.contextmanager
    def _turn(self, hold, cancel=None, units=1):
        """The engine's turn for one request: the FIFO, given back at the end unless a fair slice already did.  The
        place is taken (and given up) inside the try: an exception while waiting - a FIFO that throws instead of
        waiting - left it in the line for ever, and every request behind it waited for a turn nothing would take."""
        place = None
        try:
            if hold[0]:
                pass                                    # (the turn taken already: _queue_wait's, with keep-alives)
            elif cancel is None:
                self.fifo.acquire(units=units)
                hold[0] = True
            else:
                place = self.fifo.enqueue(units=units)
                while not cancel.is_set():
                    if self.fifo.wait_turn(place, timeout=0.05):
                        hold[0] = True
                        break
            yield
        finally:
            if place is not None:
                self.fifo.leave(place)
            if hold[0]:
                hold[0] = False
                self.fifo.release(units=units)

    def _queue_wait(self, hold, cancel, units=1) -> Iterator[tuple[str, object]]:
        """A request's wait in the FIFO for its first turn, as ("ping", None) every QUEUE_PING_S - the streams write
        them as SSE comments (": keep-alive"), which every client's parser ignores (#483: a request queued behind a
        long answer sent nothing at all, and a client with a stream-idle timeout gave up on a turn that was only
        waiting).  hold[0] is True once the turn is this request's (_turn then holds it and gives it back); a client
        that goes away meanwhile - the GeneratorExit at a ping - gives its place back here."""
        if cancel is None:                              # (no way to leave the line: _turn waits as before)
            return
        every = queue_ping_seconds()
        place = self.fifo.enqueue(units=units)
        try:
            last = time.monotonic()
            while not cancel.is_set():
                if self.fifo.wait_turn(place, timeout=0.05):
                    hold[0] = True
                    return
                if time.monotonic() - last >= every:
                    last = time.monotonic()
                    yield "ping", None
        finally:
            if not hold[0]:
                self.fifo.leave(place)

    @staticmethod
    def lowered_think_budget(budget: int, max_new, forced: int = 1, *,
                             reserve_answer: bool = False,
                             answer_reserve: int | None = None) -> tuple[int, int | None]:
        """-> (budget, soft) for a request whose output limit is `max_new` (None or 0: none): `forced` tokens of the
        close count toward that limit (</think>: 1; Inkling 2's segment end, message opening and text segment: 3).  An
        explicit per-request `answer_reserve` reserves that many tokens within `max_new` (0 = no reserve).  Otherwise, a
        limit of THINK_TINY_LIMIT or less lowers the budget (a side request such as a title must still get an answer:
        a reserve is kept for it); a larger one is the client's cap on the whole output and leaves it unless
        `reserve_answer` is set (Qwen4 / NemoChonk: keeps a quarter of `max_new`, 512..8192 tokens, so a client's
        `max_tokens` at or below the thinking budget still closes the thinking and leaves room for the answer) or
        MAYA_GLM_ANSWER_RESERVE is on.  Otherwise `soft` is the budget at which the reasoning is closed at its next
        sentence or line end, and `budget` the hard one THINK_GRACE tokens later (at most half the room the limit
        leaves after it; no room: no soft, #613)."""
        if answer_reserve is not None:
            if max_new and answer_reserve > 0:
                budget = max(1, min(budget, int(max_new) - int(answer_reserve) - forced))
        elif max_new and int(max_new) <= THINK_TINY_LIMIT:
            reserve_floor = max(0, int(os.environ.get("MAYA_GLM_THINK_RESERVE", "1024") or 1024))
            reserve = max(int(max_new) // 4, min(reserve_floor, max(1, int(max_new) // 2)))
            return max(1, min(budget, int(max_new) - reserve - forced)), None
        elif max_new and (os.environ.get("MAYA_GLM_ANSWER_RESERVE") or "").strip().lower() in ("1", "true", "on", "yes"):
            reserve = min(max(int(max_new) * 2 // 5, 512), 2048)
            budget = max(1, min(budget, int(max_new) - reserve - forced))
        elif max_new and reserve_answer:
            reserve = min(max(int(max_new) // 4, 512), 8192)
            budget = max(1, min(budget, int(max_new) - reserve - forced))
        room = (int(max_new) - budget - forced) // 2 if max_new else THINK_GRACE
        grace = max(0, min(THINK_GRACE, room))
        return (budget + grace, budget) if grace > 0 else (budget, None)

    @staticmethod
    def _resumed_sampling(sampling, produced):
        """The sampling for an engine call that goes on after `produced`: the thinking budget counts from where it got
        to (and is gone once the thinking was closed)."""
        nc = (sampling or {}).get("_think_nc")
        if isinstance(nc, dict) and nc.get("end") in produced:
            smp = dict(sampling)
            smp.pop("_think_nc", None)
            return smp
        tb = (sampling or {}).get("_think_budget")
        if not (isinstance(tb, int) and tb > 0):
            return sampling
        smp = dict(sampling)
        if (sampling or {}).get("_think_end") in produced or (sampling or {}).get("_think_end_also", -1) in produced:
            smp.pop("_think_budget", None)
            smp.pop("_think_open", None)
            smp.pop("_think_end", None)
            smp.pop("_think_end_also", None)
            smp.pop("_think_soft", None)
            smp.pop("_think_stops", None)
            smp.pop("_engine_nc_soft", None)
        else:
            topen = (sampling or {}).get("_think_open")
            if isinstance(topen, int) and not isinstance(topen, bool) and topen >= 0:
                if topen in produced:
                    used = len(produced) - 1 - produced.index(topen)
                    smp.pop("_think_open", None)
                    smp["_think_budget"] = max(1, tb - used)
                    if isinstance(smp.get("_think_soft"), int):
                        smp["_think_soft"] = max(1, smp["_think_soft"] - used)
            else:
                smp["_think_budget"] = max(1, tb - len(produced))
                if isinstance(smp.get("_think_soft"), int):
                    smp["_think_soft"] = max(1, smp["_think_soft"] - len(produced))
        return smp

    def _closed_as_rendered(self, ids, produced, think_end):
        """The tokens the engine goes on from when the SERVER closes the thinking (its budget at a sentence's end):
        `produced` (all reasoning; the prompt ends in the open <think>\\n) + think_end - written for a Qwen3.x template
        as that template renders the turn in the next request's history, `<think>\\n` + reasoning.strip() +
        `\\n</think>\\n\\n` + the answer.  The bare close (`...end.</think>`) read back as other text there, so the
        next message read the whole answer again.  Only the reasoning's trailing whitespace is written anew (the
        tokens before it stay the engine's, so it goes on from its session or a checkpoint just before); what the
        client got is not changed (the template strips the reasoning's outer whitespace).  None: as before (another
        template, or a prompt / reasoning this does not apply to)."""
        if not getattr(self.template, "qwen", False) or not produced:
            return None
        tok = self.tok
        nl, open_ = tok.encode("\n"), tok.encode("<think>", parse_special=True)
        if len(nl) != 1 or len(open_) != 1 or len(ids) < 2 or list(ids[-2:]) != [open_[0], nl[0]]:
            return None
        if any(t in self._special_ids() for t in produced):
            return None
        try:
            raw = b"".join(tok.token_bytes(t) for t in produced)
            text = raw.decode("utf-8")
        except (UnicodeDecodeError, AttributeError, KeyError, IndexError):
            return None
        body = text.strip()
        if not body or text[0].isspace():   # (leading whitespace: the next render starts the reasoning otherwise)
            return None
        want = body.encode("utf-8")
        c, have = len(produced), len(raw)
        while c > 0 and have > len(want):     # the tokens past the reasoning's last non-blank character go ...
            c -= 1
            have -= len(tok.token_bytes(produced[c]))
        while c > 0:                          # ... and one split inside a character too
            try:
                rest = want[have:].decode("utf-8")
                break
            except UnicodeDecodeError:
                c -= 1
                have -= len(tok.token_bytes(produced[c]))
        else:
            rest = body
        return list(produced[:c]) + tok.encode(rest + "\n") + [think_end] + tok.encode("\n\n")

    def _special_ids(self) -> set:
        """The vocabulary's control / user-defined tokens (<|im_end|>, </think>, ...)."""
        sp = getattr(self, "_special_id_set", None)
        if sp is None:
            types = getattr(self.tok, "token_types", None) or []
            sp = self._special_id_set = {i for i, t in enumerate(types) if t in (3, 4)}
        return sp

    def _note_written(self, ids, produced, emb) -> None:
        """A finished answer's tokens as the engine read and wrote them (prompt + answer up to its end-of-turn token),
        for _as_written: Qwen3.x always, Hy4 with MAYA_HY4_REPLY_REUSE=1, GLM with MAYA_GLM_REPLY_REUSE=1,
        IK2 with MAYA_IK2_REPLY_REUSE=1, Ling with MAYA_LING_REPLY_REUSE=1, DS4 with MAYA_DS4_REPLY_REUSE=1,
        MiniMax with MAYA_MM3_REPLY_REUSE=1, text prompts, answers ended at a stop token.  The last 4 kept."""
        hy4 = getattr(self.template, "hy4", False)
        glm = getattr(self.template, "glm_effort", False) or getattr(self.template, "glm_dsa", False)
        ik2 = getattr(self.template, "inkling", False)
        ling = getattr(self.template, "ling", False)
        ds4 = getattr(self.template, "deepseek", False)
        mm3 = getattr(self.template, "minimax", False)
        written = getattr(self.template, "qwen", False) or \
                  (hy4 and os.environ.get("MAYA_HY4_REPLY_REUSE", "0") == "1") or \
                  (glm and os.environ.get("MAYA_GLM_REPLY_REUSE", "0") == "1") or \
                  (ik2 and os.environ.get("MAYA_IK2_REPLY_REUSE", "0") == "1") or \
                  (ling and os.environ.get("MAYA_LING_REPLY_REUSE", "0") == "1") or \
                  (ds4 and os.environ.get("MAYA_DS4_REPLY_REUSE", "0") == "1") or \
                  (mm3 and os.environ.get("MAYA_MM3_REPLY_REUSE", "0") == "1")
        if not written or emb or not produced or produced[-1] not in self.stop_ids or \
                not hasattr(self.tok, "token_bytes"):
            return
        seq = list(ids) + list(produced)
        kept = [w for w in (getattr(self, "_written", None) or []) if w[1] != seq]
        self._written = [(len(ids), seq)] + kept[:3]

    def _as_written(self, new: list[int]) -> list[int]:
        """THE HISTORY IN THE MODEL'S OWN TOKENS.  A model does not always write the ids its tokenizer would give its
        text (`\\n -(` written as `\\n `+`-(`, ...), so the next request's history - the same text, tokenized again -
        left the session at the first such spot and the engine read the rest of the answer again (an ISO-8601 parser's
        thinking: 2,055 of 2,134 tokens).  Where the new prompt holds a remembered answer's text byte for byte (and
        the same special tokens), the engine's ids go in its place - the text the model reads is unchanged.  Qwen3.x
        templates for Qwen3.x / Hy4 / GLM / IK2 / Ling / DS4 (_note_written).  Anything unexpected: the prompt as rendered (never a failed request)."""
        try:
            return self._as_written_ids(new)
        except Exception as e:  # noqa: BLE001
            print(f"[maya] the history's own ids were not used ({type(e).__name__}: {e})", flush=True)
            return new

    def _as_written_ids(self, new: list[int]) -> list[int]:
        hy4 = getattr(self.template, "hy4", False)
        glm = getattr(self.template, "glm_effort", False) or getattr(self.template, "glm_dsa", False)
        ik2 = getattr(self.template, "inkling", False)
        ling = getattr(self.template, "ling", False)
        ds4 = getattr(self.template, "deepseek", False)
        mm3 = getattr(self.template, "minimax", False)
        family = "hy4" if hy4 else "glm" if glm else "ik2" if ik2 else "ling" if ling else "ds4" if ds4 else "mm3" if mm3 else ""
        debug = os.environ.get("MAYA_REPLY_REUSE_DEBUG") == "1"
        for plen, seq in getattr(self, "_written", None) or []:
            m = min(len(new), len(seq))
            k = 0
            while k < m and new[k] == seq[k]:
                k += 1
            if k == len(seq):
                return new                    # (it goes on from all of it already)
            if k < plen:
                # A turn whose head may have been re-tokenized: report it before the text splice is tried.
                if debug and family:
                    sp_ids = self._special_ids()
                    print(f"[maya] {family}: k<plen: old answer re-tokenized, trying the text splice: k={k} plen={plen} "
                          f"token={new[k] if k < len(new) else None}/{seq[k] if k < len(seq) else None} "
                          f"special={new[k] in sp_ids if k < len(new) else None}/{seq[k] in sp_ids if k < len(seq) else None} "
                          f"new={self.tok.decode(new[max(0, k - 40):k + 40])!r} "
                          f"kept={self.tok.decode(seq[max(0, k - 40):k + 40])!r}", flush=True)
                # An older answer in the head can come back with different token boundaries: the same text,
                # other ids before this turn's answer. The text splice below covers that case too.
                if not family:
                    continue                  # no answer to compare for this template
            sp = self._special_ids()
            if family:
                # a client may trim the reasoning's whitespace: compare the answer's text without it
                ei = next((x for x in range(k, len(new)) if new[x] in self.stop_ids), len(new))
                ej = next((x for x in range(k, len(seq)) if seq[x] in self.stop_ids), len(seq))
                new_text = re.sub(r"\s+", "", self.tok.decode(new[k:ei]))
                kept_text = re.sub(r"\s+", "", self.tok.decode(seq[k:ej]))
                new_special = [t for t in new[k:ei] if t in sp]
                kept_special = [t for t in seq[k:ej] if t in sp]
                if ei > k and ej > k and new_text == kept_text and new_special == kept_special:
                    print(f"[maya] {family}: {ej - k} answer ids kept as written", flush=True)
                    return seq[:ej] + new[ei:]
                if debug:
                    j = next((i for i, (a, b) in enumerate(zip(new_text, kept_text)) if a != b),
                             min(len(new_text), len(kept_text)))
                    a = new_text[j] if j < len(new_text) else None
                    b = kept_text[j] if j < len(kept_text) else None
                    print(f"[maya] {family}: splice missed: k={k} plen={plen} new_stop={ei} kept_stop={ej} "
                          f"text={len(new_text)}/{len(kept_text)} first_diff={j} new={a!r} {new_text[max(0, j - 40):j + 40]!r} "
                          f"kept={b!r} {kept_text[max(0, j - 40):j + 40]!r} "
                          f"token={new[k] if k < len(new) else None}/{seq[k] if k < len(seq) else None} "
                          f"special_new={new_special[:8]}({len(new_special)}) "
                          f"special_kept={kept_special[:8]}({len(kept_special)})", flush=True)
                continue
            tb = self.tok.token_bytes
            want = b"".join(tb(t) for t in seq[k:])
            got, j = 0, k
            while j < len(new) and got < len(want):
                got += len(tb(new[j]))
                j += 1
            if got != len(want) or b"".join(tb(t) for t in new[k:j]) != want:
                continue
            if [t for t in seq[k:] if t in sp] != [t for t in new[k:j] if t in sp]:
                continue
            return seq + new[j:]
        return new

    def _loop_guard_on(self, sampling) -> bool:
        """The loop guard for this request: its own "loop_guard" when it sends one, else the server's."""
        own = (sampling or {}).get("loop_guard")
        return own if isinstance(own, bool) else bool(self.loop_guard)

    def _guard_piece(self):
        """The text of a token for the loop guard's tool-call markers: incremental (a character split across tokens
        whole), and a tokenizer without bytes decodes the token alone (no decode of the whole answer a token)."""
        d = Detokenizer(self.tok)
        return d.push if d.inc is not None else (lambda t: self.tok.decode([t]))

    def _qwen4moe_guard(self) -> bool:
        """This engine is Qwen4's (its INFO's engine_kind is qwen4moe): the fragment-storm detector (loop_guard) and
        the answer-salad guard (answer_salad) are the model's own - no other engine's behaviour changes."""
        info = getattr(self.engine, "info", None)
        return isinstance(info, dict) and info.get("engine_kind") == "qwen4moe"

    def _block_suffixes(self, blocked, tools, kwargs):
        """{(name, args): (ToolRepeat, ids, thinks)}: for each blocked call (loop_guard.tool_blocked) the prompt that
        follows the model's completed tool-call block when the server answers it itself - its turn close, the tool
        result loop_guard.block_result, a user message loop_guard.block_note and the next assistant turn's opening
        (`thinks`: that opening is an open thinking block, which run() starts with loop_guard.block_steer).  None for
        a template with no supported call boundary or one that does not render a turn as a prefix of the next."""
        call_end = CALL_END
        if getattr(self.template, "deepseek", False):
            from serve.ds41_encoding import dsml_token, tool_calls_block_name
            # The parser rewrites DSML into CALL_END internally; the prompt and generated token IDs still use
            # the original DSML. Slice after the outer block, not an invoke or a legacy tag inside an argument.
            call_end = f"</{dsml_token}{tool_calls_block_name}>"
        elif getattr(self.template, "hy4", False):   # (Hy4-flash: the end of its wrapper, after the last call's own)
            call_end = "</tool_calls%s>" % self.template.hy4_tag
        elif getattr(self.template, "nemochonk", False):
            call_end = "</s>"
        out = {}
        for key, rep in blocked.items():
            call = {"id": "call_loop_guard", "type": "function",
                    "function": {"name": key[0], "arguments": json.loads(key[1])}}
            head = [{"role": "user", "content": "."}, {"role": "assistant", "content": "", "tool_calls": [call]}]
            tail = [{"role": "tool", "tool_call_id": "call_loop_guard", "content": loop_guard.block_result(rep)},
                    {"role": "user", "content": loop_guard.block_note(rep)}]
            try:
                p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
                f = self.template.render(head + tail, tools=tools, **kwargs)
            except Exception as e:                  # (a template that wants more than this: notes only)
                print(f"[maya] loop guard: cannot block `{rep.name}` with this template ({e})", flush=True)
                return None
            if kwargs.get("enable_thinking") is False and f.endswith("<think>"):
                f += "</think>"                     # (as render_ids)
            if not f.startswith(p) or call_end not in p:
                return None
            out[key] = (rep, self.tok.encode(p[p.rindex(call_end) + len(call_end):] + f[len(p):], parse_special=True),
                        self._opens_thinking(f))
        return out

    def _keep_suffix(self, tools, kwargs, note=loop_guard.KEEP_NOTE):
        """(ids, thinks): the prompt that follows the model's own last words when it would end its turn short in a
        conversation that repeats itself (loop_guard.stops_short) - the template's turn end, a user message
        `note` (default loop_guard.KEEP_NOTE) and the next assistant turn's opening (`thinks`: an open thinking
        block).  None for a template that does not render a turn as a prefix of the next."""
        mark = "\u2063keep\u2063"                  # (the model's words, wherever the template puts them)
        head = [{"role": "user", "content": "."}, {"role": "assistant", "content": mark}]
        try:
            p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
            f = self.template.render(head + [{"role": "user", "content": note}], tools=tools, **kwargs)
        except Exception:
            return None
        if kwargs.get("enable_thinking") is False and f.endswith("<think>"):
            f += "</think>"
        if mark not in p or mark not in f:          # (the template keeps the assistant's words in the next turn)
            return None
        # what follows the model's own last words: the template's turn end, the note, the next assistant opening.
        # (Not "p's tail plus f past p": a template may render the assistant turn it ends differently from the one
        # before a user message - DeepSeek with no tools opens the current thinking with <think> and the earlier one
        # without, so p is not a prefix of f there; f's own copy of the words is the same position in both.)
        tail = f[f.rindex(mark) + len(mark):]
        if not tail:
            return None
        return (self.tok.encode(tail, parse_special=True), self._opens_thinking(f))

    def _opens_thinking(self, prompt: str) -> bool:
        """Whether a rendered prompt ends in an open thinking block (Hy4-flash's is its suffixed <think:..>)."""
        opens = getattr(self.template, "opens_thinking", None)
        return bool(opens(prompt)) if callable(opens) else prompt.rstrip().endswith("<think>")

    def _collapse(self, messages):
        """A conversation that carries a loop across turns (loop_guard.collapse): its prompt without what the model
        already wrote - only that prompt changes."""
        c = loop_guard.collapse(messages)
        if c is None:
            return messages
        print(f"[maya] loop guard: the conversation repeats itself - left out of the prompt: {c.paragraphs} pieces "
              f"of the model's own text it had written before, {c.rounds} tool rounds that repeat earlier ones",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["collapsed"] += 1
        return c.messages

    def _kept_going(self, kept, text):
        print(f"[maya] loop guard: the model would end its turn with nothing ({' '.join(text.split())[:80]!r}): "
              f"kept going ({kept}. time in this answer)", flush=True)
        with self.status_lock:
            self.loop_guard_counts["kept_going"] += 1

    def _tool_blocked(self, rep, tries):
        print(f"[maya] loop guard: `{rep.name}` again after {loop_guard.TOOL_NUDGES} notes ({rep.times} runs, the same "
              f"result): blocked ({tries}. time in this answer), not run - a note, the thinking steered away and on",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["tool_blocked"] += 1

    def _tool_repeat(self, messages):
        """The loop guard across turns (loop_guard.tool_repeat): the request's last tool call, made again and again
        with the same arguments and the same result - a user message with loop_guard.tool_note() follows its result
        (inside the result GLM-5.3 ran the call again; as a message of its own it moved on).  Only this prompt changes:
        the client's conversation stays as it sent it (its next request matches the kept one up to that result, so
        only the tail is read again)."""
        rep = loop_guard.tool_repeat(messages)
        if rep is None:
            return messages
        print(f"[maya] loop guard: `{rep.name}` {rep.times} times with the same arguments and result: a note after it",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["tool_repeats"] += 1
        return messages + [{"role": "user", "content": loop_guard.tool_note(rep)}]

    def _loop_noted(self, act, written: int):
        """A loop the guard broke: a line in the server window, and the Monitor's count."""
        print(f"[maya] loop guard: {act.describe()}"
              f"{' (now ' + format(written, ',') + ' tokens)' if act.kind != loop_guard.STOP else ''}", flush=True)
        with self.status_lock:
            c = self.loop_guard_counts
            c["detected"] += 1
            c[{loop_guard.PENALTY: "penalised", loop_guard.CLOSE_THINKING: "thinking_closed",
               loop_guard.STOP: "stopped"}[act.kind]] += 1
            if getattr(act, "storm", False):
                self.loop_guard_storms += 1

    def _sliced(self, ids, max_new, sampling, cancel, emb, hold, stat, guard=None) -> Iterator[int | None]:
        """engine.generate(), in fair slices (MAYA_FAIR_SLICE_S): once this answer has been decoding that long and
        another request waits for the engine, the engine stops here, the FIFO goes to the next request and this one
        queues behind it.  Back in turn, it goes on with prompt + what it already wrote as the new prompt: the
        engine's conversation slots hold this prompt's state, so only the tokens written since are read again (a
        prompt read is ~30x a decode step's speed).  Concurrent chats then all move on instead of waiting behind the
        longest answer, and a short side request (an agent's title, a summary) no longer waits for a whole turn.
        The caller sees one stream of token ids (None: a heartbeat, also while queued again).  `hold[0]` says
        whether this request holds the FIFO now.  Not for image prompts: their state is never kept in a slot.

        With the loop guard (`guard`, serve/loop_guard.py) every id goes through it and the caller gets only what
        lies before the short tail it holds back (what could still be a loop's repeats, at most HOLD_MAX tokens).  A
        loop restarts the engine the same way, at once and still holding the FIFO: prompt + what is kept (the repeats
        not sent yet dropped; after a third loop in the thinking, the model's end-of-thinking token too) with a short repetition penalty, which a call
        of its own ends and the request's own sampling follows; or the answer ends there (LOOP_STOP).  Until then the
        engine calls and their sampling are the ones without it."""
        produced, cur, left, smp = [], list(ids), max_new, sampling
        starts0 = (sampling or {}).get("_starts")       # (the answer's opening, Service.prepare: its first call's)
        segments = []                                   # each slice's DONE (engine.last), summed at the end
        sent = 0                                        # produced[:sent] went to the caller (the guard holds the rest)
        # the thinking budget closed at a sentence's or line's end (THINK_GRACE, #613): past `soft` tokens of
        # reasoning, the first token that ends one is followed by the end of the thinking - this call stops there and
        # the next goes on with it (the engine's own close, its think_budget, comes later, for reasoning with none).
        # Not for a Qwen4 engine that closes it there itself (GEN think_soft: qwen4moe_chat.engine_closes_thinking)
        soft, think_end = (sampling or {}).get("_think_soft"), (sampling or {}).get("_think_end")
        engine_nc_soft = bool((sampling or {}).get("_engine_nc_soft")) or (
            (sampling or {}).get("_think_open") is not None and bool((sampling or {}).get("_think_stops")))
        soft_text = self._guard_piece() if isinstance(soft, int) and isinstance(think_end, int) and \
            not engine_nc_soft and \
            not qwen4moe_chat.engine_closes_thinking(self.template, sampling, getattr(self.engine, "info", None)) \
            else None
        # Qwen4: a <tool_call> in the reasoning ends it too (GEN think_end_also: the engine's budget ends there), and
        # the server's own close is not made inside the call
        end_also = (sampling or {}).get("_think_end_also")
        tail_text = ""
        # NemoChonk ([THINK]...[/THINK]): the model opens its reasoning itself with nc["open"] (not in the prompt),
        # so track thinking tokens only after that token appears and close with nc["end"] at a sentence end (soft) or
        # at the hard budget; a direct answer without [THINK] is never touched.
        nc_cfg = (sampling or {}).get("_think_nc")
        nc_cfg = dict(nc_cfg) if isinstance(nc_cfg, dict) else None
        nc_in, nc_n, nc_tail = False, 0, ""
        nc_piece = self._guard_piece() if nc_cfg is not None else None
        while True:
            last0 = getattr(self.engine, "last", None)
            if produced and starts0:   # (a later call - a fair slice, a restart - goes on after the opening)
                smp = {**(smp or {}), "_starts": openings_left(starts0, produced)}
            smp_call, n_call = guard.sampling(smp, len(produced), left) if guard is not None else (smp, left)
            gen = self.engine.generate(cur, n_call, smp_call, cancel, embeddings=emb) if emb else \
                self.engine.generate(cur, n_call, smp_call, cancel)
            slice_s, t0, cut, pausing, claimed = fair_slice_seconds(), None, False, False, False
            closing = False
            act, got, closed, closed_soft = None, 0, False, True   # loop guard; call tokens; budget close; soft vs hard
            try:
                for t in gen:
                    if t is not None and t in self.stop_ids:   # (the caller may stop reading right at it)
                        self._note_written(ids, produced + [t], emb)   # (Qwen3.x / Hy4: the next history in these ids)
                    if guard is None:
                        yield t
                    elif t is None:
                        yield None
                    if t is None:
                        continue
                    produced.append(t)
                    if soft_text is not None:
                        if t == think_end or (t == end_also and end_also is not None):
                            soft_text = None            # (closed: by the model, the engine's budget, or a call)
                        else:
                            tail_text = (tail_text + (soft_text(t) or ""))[-16:]
                            if len(produced) >= soft and think_boundary(tail_text) and len(produced) < max_new - 1:
                                closed = True
                    elif nc_cfg is not None:
                        if not nc_in:
                            if t == nc_cfg["open"]:
                                nc_in, nc_n, nc_tail = True, 0, ""
                        elif t == nc_cfg["end"]:
                            nc_in, nc_cfg = False, None   # (closed by the model itself)
                        elif t not in self.stop_ids:
                            nc_n += 1
                            nc_tail = (nc_tail + (nc_piece(t) or ""))[-16:]
                            nc_soft, nc_hard = nc_cfg.get("soft"), nc_cfg["hard"]
                            if len(produced) < max_new - 1:
                                if isinstance(nc_soft, int) and nc_n >= nc_soft and think_boundary(nc_tail):
                                    closed, closed_soft = True, True
                                elif nc_n >= nc_hard:
                                    closed, closed_soft = True, False
                    if guard is not None:
                        got += 1
                        act = guard.push(t, len(produced)) if not closed else None
                        if act is not None:
                            break                       # (gen.close(): STOP + drain, still holding the FIFO)
                        while sent < len(produced) - (guard.hold if not closed else 0):
                            sent += 1
                            yield produced[sent - 1]
                    if closed:
                        break                           # (gen.close(): STOP + drain, still holding the FIFO)
                    if t0 is None:
                        t0 = time.monotonic()
                    if slice_s > 0 and not pausing and not emb and not self.stopping and len(produced) < max_new \
                            and self.fifo.waiting() and time.monotonic() - t0 >= slice_s \
                            and self.fifo.claim_yield(slice_s):     # (one runner a waiter, not every runner)
                        claimed = True
                        if getattr(self.engine, "can_pause", False):
                            # PAUSE: the engine keeps the state with what it wrote; the tokens it still writes
                            # before its DONE go to the client as usual, so the next prompt continues that state
                            self.engine.pause(keep=len(cur) == len(ids))   # its first slice
                            pausing = True
                        else:
                            cut = True
                            break
                if pausing:
                    done = getattr(self.engine, "last", None)
                    cut = len(produced) < max_new and (done is last0 or (done or {}).get("finish") == "cancel")
            except GeneratorExit:
                closing = True
                raise
            finally:
                gen.close()                             # STOP + drain to this slice's DONE, still holding the FIFO
                if claimed and not (cut and not closed and act is None):
                    self.fifo.unclaim_yield()           # (it ends, or goes on some other way: no place given up)
                fresh = getattr(self.engine, "last", None)
                if fresh is not None and fresh is not last0:
                    segments.append(fresh)
                    # Closing at EOS or on disconnect skips the final merge below. Any resumed
                    # request needs all its calls, including the DONE drained by gen.close().
                    if closing and len(segments) > 1:
                        self.engine.last = merge_calls(segments)
            if closed:                                  # the budget, at a sentence's or line's end (or hard limit)
                if nc_cfg is not None:
                    close_id = nc_cfg["end"]
                    nc_soft, nc_hard = nc_cfg.get("soft"), nc_cfg["hard"]
                    produced.append(close_id)
                    sent = len(produced)
                    nc_in, nc_cfg = False, None
                    yield close_id
                    if guard is not None:
                        guard.thinking_closed(produced)
                    if closed_soft and isinstance(nc_soft, int):
                        print(f"[maya] thinking reached its budget ({nc_soft} tokens): closed at the end of a "
                              f"sentence or line, {nc_n - nc_soft} tokens later; answering", flush=True)
                    else:
                        print(f"[maya] thinking reached its budget ({nc_hard} tokens"
                              f"{f', {nc_soft} + {nc_hard - nc_soft} without a sentence end' if nc_soft else ''})"
                              ": closed, answering", flush=True)
                else:
                    later = len(produced) - soft
                    canon = self._closed_as_rendered(ids, produced, think_end)
                    if canon is not None:               # (the engine goes on from a checkpoint inside the answer)
                        produced[:] = canon
                    else:
                        produced.append(think_end)
                    sent = len(produced)
                    soft_text = None
                    yield think_end
                    if guard is not None:
                        guard.thinking_closed(produced)
                    print(f"[maya] thinking reached its budget ({soft} tokens): closed at the end of a sentence or "
                          f"line, {later} tokens later; answering", flush=True)
                if cancel.is_set() or self.stopping:
                    break
                cur, left = list(ids) + produced, max_new - len(produced)
                smp = self._resumed_sampling(sampling, produced)
                continue
            if act is not None:                         # a loop: what is kept, then on from there - or the end
                del produced[max(sent, len(produced) - act.drop):]   # (what was sent stays sent: only the held tail goes)
                if act.kind == loop_guard.CLOSE_THINKING:
                    produced.append(guard.think_end)
                if nc_cfg is not None:
                    if nc_cfg["end"] in produced:
                        nc_in, nc_cfg = False, None
                    elif nc_cfg["open"] in produced:
                        nc_in = True
                        nc_n = len(produced) - 1 - produced.index(nc_cfg["open"])
                    else:
                        nc_in, nc_n = False, 0
                guard.resume(produced, act)
                self._loop_noted(act, len(produced))
                if act.kind == loop_guard.STOP or len(produced) >= max_new or cancel.is_set() or self.stopping:
                    break
                cur, left = list(ids) + produced, max_new - len(produced)
                smp = self._resumed_sampling(sampling, produced)
                continue
            if not cut:
                if guard is not None and n_call < left and got >= n_call and produced[-1] not in self.stop_ids \
                        and not cancel.is_set() and not self.stopping:
                    # the guard's penalty ended that call: on with the request's own sampling, still holding the FIFO
                    cur, left = list(ids) + produced, max_new - len(produced)
                    smp = self._resumed_sampling(sampling, produced)
                    continue
                break
            with self.status_lock:
                mine = dict(self.status)
                stat.clear()                            # queued again: not decoding, so no part of the live rate
                stat.holding = False
                self.active -= 1
                hold[1] = False
                self.status["busy"] = self.active > 0
                self.status["queued"] += 1
                self._sync_latest_locked()
            waiting = self.fifo.waiting()
            place = self.fifo.yield_place(units=1)      # in line, and the place free, in one step: behind whoever waits now
            hold[0] = False
            print(f"[maya] fair slice: {len(produced)} tokens written, the engine goes to the next request "
                  f"({waiting} waiting); this one continues after it", flush=True)
            try:
                while not self.fifo.wait_turn(place, timeout=0.1):
                    if cancel.is_set() or self.stopping:
                        return
                    yield None                          # keeps the client's watchdog calm while queued again
                hold[0] = True
            finally:
                if not hold[0]:                         # the client went away while queued again
                    self.fifo.leave(place)
                with self.status_lock:
                    self.status["queued"] -= 1
            with self.status_lock:
                self.active += 1
                self.touch_telemetry()
                hold[1] = True
                stat.holding = True
                self.status.update({k: mine[k] for k in ("busy", "phase", "prompt_tokens", "started", "tool", "tail",
                                                         "max_tokens") if k in mine},
                                   generated=len(produced))
            if self.stopping or cancel.is_set():
                break
            if hasattr(self.engine, "alive") and not self.engine.alive():   # it died in the request in between
                # (the lock, the double check and the FIFO's capacity sync of ensure_engine - the bare restart here
                #  raced a second seat holder restarting at the same time into a second engine process, the first
                #  one left an orphan on the GPUs; the caller holds the FIFO: its seat was granted just above)
                self.ensure_engine()
            cur, left = list(ids) + produced, max_new - len(produced)
            smp = self._resumed_sampling(sampling, produced)   # (the thinking budget counts from where it got to)
        if len(segments) > 1:                           # the request's figures, over all its slices
            self.engine.last = merge_calls(segments)
        lastd = getattr(self.engine, "last", None)
        if isinstance(lastd, dict) and (lastd.get("prompt_tokens") or 0) > len(ids):
            self.engine.last = own_prompt_figures(lastd, len(ids))   # (the first call's DONE was not seen)
        if guard is not None and not cancel.is_set():   # the end: what the guard still held back
            while sent < len(produced):
                sent += 1
                yield produced[sent - 1]
            if guard.events and guard.events[-1].kind == loop_guard.STOP:
                yield LOOP_STOP                         # (run(): the answer ends here, finish "stop")

    def run(self, ids, thinking, tools, max_new, sampling, cancel) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..}).  Inkling 2's
        hidden thinking (prepare: a picture with thinking off, IK2_HIDDEN_THINK) has its reasoning events left out."""
        answer = self._answer(ids, thinking, tools, max_new, sampling, cancel)
        if (getattr(self.template, "deepseek", False) or getattr(self.template, "nemochonk", False)) and \
                self.think_end_id is not None:
            answer = reclose_as_reasoning(answer)      # (its THINK_CLOSED items: #1392)
        if getattr(self.template, "inkling", False) and (sampling or {}).get("_prefill") == IK2_HIDDEN_THINK:
            return without_reasoning(answer)
        return answer

    def _answer(self, ids, thinking, tools, max_new, sampling, cancel) -> Iterator[tuple[str, object]]:
        """run()'s answer, every event of it."""
        defaults = {**self.sampling_defaults, **self.shared}   # the config's, then the Chat settings shared with apps
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        responses = (sampling or {}).get("_responses") is True
        single_tool = responses and (sampling or {}).get("parallel_tool_calls") is False
        glm = getattr(self.template, "glm_effort", False) or getattr(self.template, "glm_dsa", False)
        reject_tool_protocol = glm and (sampling or {}).get("_api") in ("openai", "web")
        def new_parser(in_thinking=None, note=False):
            # (in_thinking: the segment's prompt already closed the thinking - see keep, below - so its first token
            # is the answer's, not the reasoning's; NemoChonk opens its reasoning itself with [THINK])
            nemochonk = getattr(self.template, "nemochonk", False)
            t_init = False if (nemochonk and in_thinking is None) else (
                thinking if in_thinking is None else thinking and in_thinking)
            return OutputParser(thinking=t_init, tools=tools,
                                stream_tools=True, dsml=getattr(self.template, "deepseek", False),
                                token_only_end=(getattr(self.template, "deepseek", False) or
                                                nemochonk) and self.think_end_id is not None,
                                quoted_think_end=(getattr(self.template, "glm_effort", False)
                                                  or getattr(self.template, "glm_dsa", False)),
                                minimax=getattr(self.template, "minimax", False),
                                inkling=getattr(self.template, "inkling", False),
                                nemochonk=nemochonk,
                                strict_tools=responses, single_tool=single_tool,
                                unions=getattr(self.template, "glm_dsa", False), inkling_note=note,
                                qwen4=getattr(self.template, "qwen4", False),
                                reject_tool_protocol=reject_tool_protocol)
        prefill = (sampling or {}).get("_prefill") or ""   # the call's opening, already in the prompt (prepare)
        # Inkling 2, thinking off (the prompt opened the answer's text): a note of its reasoning there, followed by a
        # second message, is the reasoning (IK2_TEXT_PREFILL).  Only the request's own first parser reads it so
        parser = new_parser(note=bool(getattr(self.template, "inkling", False)) and not thinking and
                            prefill == IK2_TEXT_PREFILL)
        # calls the loop guard blocks in this answer (prepare, _block_suffixes): {(name, args): (ToolRepeat, ids)}.
        # While there are any, the answer's calls are held back (`pending`) until it ends; one that ends it alone
        # with a blocked call never goes out - the server answers it in the prompt and the model goes on, as often as
        # it takes (only max_tokens ends it, as any answer)
        blocked = dict((sampling or {}).get("_blocked") or {})
        keep = blocked.pop("_keep", None)           # (ids, thinks, seen): the answer may not end the turn short
        think_resume = (sampling or {}).get("_think_resume")   # (ids, thinks): a quoted marker inside the thinking
        think_restarts = 0                          # times the thinking was resumed in this answer
        said = []                                   # this engine call's text for the user (stops_short)
        reason_said = []                            # its reasoning's text (a call the model wrote in it, salvaged below)
        join = None                                 # after a keep: the paragraph break before the continuation (#921)
        kept = 0                                    # times it was kept going in this answer
        called = False                              # it wrote a tool call (then its turn does not end here)
        pending, tries, sent_call = [], {}, False
        seg = {"prompt": ids, "ids": [], "next": None}   # this engine call's prompt and tokens; the next one's
        pre_events = parser.feed(prefill) if prefill else []
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        reasoning_tokens = 0
        note_tokens = 0                                 # (Inkling's held note: reasoning tokens once it is the reasoning)
        held = ""                                       # text that may be the start of a stop marker (stop_texts)
        # the client's own stop strings (OpenAI "stop", Anthropic "stop_sequences"): the answer ends before one.  They
        # apply to the answer, not inside the reasoning; the model's own end-of-turn markers apply everywhere
        client_stops = client_stop_strings(sampling)
        matched = None                                  # the client stop string that ended the answer
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        raw_ids = []                                    # every generated id (MAYA_DEBUG: dump raw model text)
        guards = []                                     # this request's loop guard (the Monitor's row says what it did)
        # logprobs (a request that asks): each token's entry waits in lp_wait until text goes out, then rides with the
        # first text event (content or reasoning) after it.  The tokens of a tool call and of the end of the thinking
        # (a feed that leaves the reasoning: what waits then and is not the reasoning's last text) are none of the text
        # and are dropped, as are those of a stop string that ends the answer with no text before it (with text before
        # it, they go with that text); the end-of-turn token is never one (it ends the answer before its entry)
        n_top, lp_wait = logprobs_asked(sampling), []

        def with_lp(evs, was):
            if n_top is not None:
                crossed = was == "reasoning" and parser.state != "reasoning"
                for ev in evs:
                    if ev.kind in ("content", "reasoning") and ev.text:
                        if crossed and ev.kind == "content":
                            lp_wait.clear()
                            crossed = False
                        ev.logprobs = list(lp_wait)
                        lp_wait.clear()
                    elif ev.kind in ("tool_start", "tool_args", "tool_call"):
                        lp_wait.clear()
                if crossed:
                    lp_wait.clear()
            return evs
        emb = getattr(self.embeddings, "path", None)
        # Identity token: only a DONE line replaces engine.last, so a request that died, errored or was
        # disconnected must not have the PREVIOUS request's decode figures recorded as its own.  engine_last0 is
        # the snapshot before the queue wait (a request that never gets its seat); once the seat is held the
        # finally compares against `before` (the seat's snapshot, taken under the turn): a request that queued
        # behind another one saw THAT one's DONE replace engine.last before its own turn, and with the stale
        # pre-queue snapshot adopted it as its own figures otherwise (totals and the savings ledger double-counted)
        engine_last0 = getattr(self.engine, "last", None)
        calls: list[dict] = []                          # each finished engine call's DONE (segments()), merged at the end
        counted, my_started, my_first, queued = False, time.time(), None, False
        stat = RequestStat()                            # this request's live figures
        stat.model = self.model
        stat.api = (sampling or {}).get('_api')
        stat.prompt_excerpt = self._prompt_excerpt(ids)
        stat.spec_off = request_spec_off(sampling)
        stat.prompt_tokens, stat.max_tokens, stat.arrived = len(ids), max_new, my_started
        with self.status_lock:
            self.live_requests.append(stat)             # (the Monitor's per-request bars: from here to its end)
            self.status["queued"] += 1
            queued = True                               # counted as waiting until its turn comes (below, or in finally)
            observation = (sampling or {}).get("_monitor_admission")
            if observation is not None and not observation.get("claimed"):
                observation["claimed"] = True
                stat.id, stat.switch_s = observation["id"], observation["switch_s"]
                stat.load_s = observation["load_s"]
        hold = [False, False]                           # holds the FIFO (fair slices let go of it); counts as active
        asked = time.monotonic()
        try:
            yield from self._queue_wait(hold, cancel)   # (#483: keep-alives while queued; the turn taken there)
            with self._turn(hold, cancel):
                with self.status_lock:
                    self.status["queued"] -= 1
                    queued = False
                waited = time.monotonic() - asked
                if waited >= QUEUE_LOG_S:               # a long wait is worth a line: it is what a wedged FIFO looked like
                    print(f"[maya] this request waited {waited:.0f} s for the engine "
                          f"({self.fifo.waiting()} request(s) behind it)", flush=True)
                if cancel.is_set():
                    yield "done", {"finish": "cancel", "completion_tokens": 0}
                    return
                if self.stopping:
                    raise ValueError("the server is stopping: send the request again once the model is back")
                if self.vision is not None and self.vision.owed:   # memory an encode borrowed, not back yet
                    self.vision.settle()
                self.ensure_engine()   # after an idle unload, or issue #27: it died in an earlier request
                self.engine_for(self.alone_reason(sampling, emb))   # (two GPUs: what runs on the AMD GPU alone)
                with self.status_lock:
                    self.status.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids), generated=0,
                                       started=time.time(), tool=None, tail="", max_tokens=max_new)
                    self.latest_request = stat
                    self.active += 1
                    self.touch_telemetry()
                    counted = hold[1] = True
                    my_started = self.status["started"]
                    stat.started = my_started
                    stat.prompt_tokens = len(ids)
                    stat.max_tokens = max_new
                    stat.holding = True
                    self.last_request_at = time.time()
                before = getattr(self.engine, "last", None)
                last_print = time.time()
                # the thinking budget goes to the engine with the request: a reasoning block still open after that many
                # tokens is closed there (its next token is </think>) and the answer follows in the same decode
                req_budget = request_think_budget(sampling)
                req_reserve = request_answer_reserve(sampling)
                effective_budget = self.think_budget if req_budget is None else req_budget
                explicit_reserve = req_budget is None and bool(req_reserve) and bool(max_new)
                is_nc = bool(getattr(self.template, "nemochonk", False))
                in_think = bool(thinking) and self.think_end_id is not None and not is_nc   # (tracked with no budget too, #786)
                budgeted = in_think and (effective_budget > 0 or explicit_reserve)   # (0 = no budget: the end token is still tracked)
                # Inkling 2 (no think tags): the server closes a thinking segment itself (_sliced: think_close_ids)
                # (no budget set - Inkling's default - and a tiny output limit: the limit is the budget, lowered below
                #  so that a reserve is kept for the answer; without it a small max_tokens or a JSON reply could be
                #  thought away whole and come back empty, #1397)
                ink_tiny = req_budget is None and not effective_budget and bool(max_new) and \
                    int(max_new) <= THINK_TINY_LIMIT
                ink_think = bool(thinking) and bool(self.think_close_ids) and \
                    (effective_budget > 0 or ink_tiny or explicit_reserve) and \
                    (getattr(self.engine, "info", None) or {}).get("think") == 1
                # NemoChonk ([THINK]...[/THINK]): opens reasoning itself with think_open_id (not in the prompt), so
                # _sliced tracks thinking only once [THINK] appears and closes with [/THINK] at a sentence end. When
                # the client caps max_tokens, keep an answer reserve so small caps (<= 4096 etc.) never come back
                # empty; when uncapped, leave the default output unchanged unless a per-request budget/reserve is set.
                nc_client_cap = int((sampling or {}).get("max_completion_tokens") or
                                    (sampling or {}).get("max_tokens") or 0)
                nc_room = max(0, self.engine.max_context - CTX_SLACK - len(ids))
                nc_capped = nc_client_cap > 0 or (bool(max_new) and nc_room > 0 and int(max_new) < nc_room)
                nc_small = nc_capped and req_budget is None and not effective_budget and bool(max_new) and \
                    int(max_new) <= NC_THINK_RESERVE_LIMIT
                nc_explicit = (req_budget is not None and req_budget > 0) or explicit_reserve
                nc_think = is_nc and self.think_open_id is not None and self.think_end_id is not None and (
                    nc_explicit or (nc_capped and (effective_budget > 0 or nc_small)))
                budgeted = budgeted or ink_think or nc_think
                # The thinking budget is the request's (`thinking_budget` / `reasoning_budget`) when set, else the
                # config's ("thinking_budget"); a request's max_tokens (or the context left) lowers it only when that
                # output limit is tiny, THINK_TINY_LIMIT (1024) tokens or fewer - a side request such as a title, which
                # must still get an answer: a reserve is kept for it (a quarter, with a preferred floor of
                # MAYA_GLM_THINK_RESERVE, 1024, capped at half the limit). A larger limit is the client's cap on the
                # whole output and leaves the budget alone: a chat client's max_tokens=4096 used to cut the thinking to
                # ~3K tokens and close it while the model was still reasoning. The forced </think> also consumes one
                # token of max_new, so account for it.
                think_budget = effective_budget or (int(max_new) if budgeted else 0)
                # GLM-5.3, a request that asks for Max itself (asked_max) while the budget is the default: the long
                # budget (think_budget_max, 65536; the owner, 2026-11-07) as far as its room allows - max_new (its
                # max_tokens, or the context left) keeps THINK_LONG_RESERVE for the answer - and never below the
                # budget every level gets; the limits below apply to it alike
                top = getattr(self, "think_budget_max", 0)
                if req_budget is None and top > think_budget > 0 and max_new and self.asked_max(sampling):
                    think_budget = min(top, max(think_budget, int(max_new) - THINK_LONG_RESERVE))
                soft = None                             # (the budget closed at a sentence's or line's end: _sliced)
                if budgeted:
                    # Inkling: the forced close is its segment's end, the next message's opening and the text segment
                    think_budget, soft = self.lowered_think_budget(
                        think_budget, max_new, len(self.think_close_ids) + 1 if ink_think else 1,
                        reserve_answer=bool(getattr(self.template, "qwen4", False)) or (nc_think and nc_capped),
                        answer_reserve=req_reserve)
                if ink_think:
                    # (the engine closes the segment in its decode, GEN's think_*: StrataEngine.sampling_keys; the
                    #  forced tokens are the segment's end and the next message's opening, then its pick among `after`:
                    #  its text segment, or a call to one of the request's tools)
                    after = (sampling or {}).get("_think_after") or [[self.think_text_id]]
                    stops = getattr(self, "_think_stops", None)
                    if stops is None:
                        stops = self._think_stops = think_stop_tables(self.tok)
                    sampling = {**{k: v for k, v in (sampling or {}).items() if k != "_think_after"},
                                "_think_ink": {"soft": soft if soft is not None else think_budget, "hard": think_budget,
                                               "open": self.think_open_id, "end": self.think_close_ids[0],
                                               "after": [[self.think_close_ids[1], *q] for q in after], "stops": stops}}
                elif nc_think:
                    info = getattr(self.engine, "info", None) or {}
                    if info.get("think_open") in (1, "1") and self.think_open_id is not None and self.think_end_id is not None:
                        sampling = {**(sampling or {}), "_think_budget": think_budget,
                                    "_think_end": self.think_end_id}
                        # A prompt already ending in [THINK] starts open: omit _think_open so the engine tracks
                        # think_budget immediately instead of waiting for a second [THINK].
                        if not (ids and ids[-1] == self.think_open_id):
                            sampling["_think_open"] = self.think_open_id
                        if soft is not None:
                            sampling["_think_soft"] = soft
                            stops = getattr(self, "_think_stops", None)
                            if stops is None:
                                stops = self._think_stops = think_stop_tables(self.tok)
                            if stops:
                                sampling["_think_stops"] = stops
                                sampling["_engine_nc_soft"] = True
                    else:
                        sampling = {**(sampling or {}),
                                    "_think_nc": {"open": self.think_open_id, "end": self.think_end_id,
                                                  "soft": soft, "hard": think_budget}}
                elif budgeted:
                    sampling = {**(sampling or {}), "_think_budget": think_budget, "_think_end": self.think_end_id}
                    if getattr(self, "q4_call_id", None) is not None:
                        sampling["_think_end_also"] = self.q4_call_id
                    if soft is not None:
                        sampling["_think_soft"] = soft
                        if getattr(self.template, "deepseek", False) or \
                                qwen4moe_chat.engine_soft_closes(self.template, getattr(self.engine, "info", None)):
                            stops = getattr(self, "_think_stops", None)
                            if stops is None:
                                stops = self._think_stops = think_stop_tables(self.tok)
                            if stops:
                                sampling["_think_stops"] = stops
                # MAYA_DS4_RESTORE_POINTS: where the DeepSeek engine keeps restore points for this prompt (never a
                # client's own `_restore`).  Pictures too: the engine reads a span whole, so it moves a point inside
                # one to the span's start, and a prompt with another picture there goes back no further than that
                # place (the points past it are given up).  Without them a client that sends only its newest picture
                # - the one before gone from the history, a few hundred tokens from the end - had the whole
                # conversation read again from token 0 on every picture (#1007)
                if sampling and "_restore" in sampling:
                    sampling = {k: v for k, v in sampling.items() if k != "_restore"}
                on, tail = restore_point_settings()
                if on and getattr(self.template, "deepseek", False):
                    pts = (deepseek_restore_points_fast if prompt_memo_on() and isinstance(ids, list)
                           else deepseek_restore_points)(ids, self.ds_user_id, self.ds_system_id, tail)
                    if pts:
                        sampling = {**(sampling or {}), "_restore": pts}
                elif on and getattr(self.template, "ling", False) and self.ling_human_seq:
                    pts = ling_restore_points(ids, self.ling_human_seq, tail)
                    if pts:
                        sampling = {**(sampling or {}), "_restore": pts}
                elif on and getattr(self, "q4_turns", None) is not None:   # (Qwen4: at its turn boundaries)
                    pts = self.q4_turns.restore_points(ids, tail, RESTORE_LEAST)
                    if pts:
                        sampling = {**(sampling or {}), "_restore": pts}
                # MAYA_REUSE_CHECK=1: the prompt's turns, which the engine's reuse-check line is read against
                # (StrataEngine._reuse_note) - never a client's own `_turns`
                if sampling and "_turns" in sampling:
                    sampling = {k: v for k, v in sampling.items() if k != "_turns"}
                if reuse_check_on() and getattr(self.template, "deepseek", False) and ids:
                    sampling = {**(sampling or {}), "_turns": self.reuse_turns(ids)}

                def attempts(prompt, left):
                    """The engine's tokens.  When its numbers went non-finite (a NaN or an infinity in a route: the
                    engine's ERR says "non-finite") before the first token, the engine has dropped that conversation's
                    state and the request runs once more, its prompt read from token 0."""
                    for again in (False, True):
                        guard = loop_guard.ToolSafeGuard(self.think_end_id, parser.state == "reasoning",
                                                         piece=self._guard_piece(),
                                                         storms=self._qwen4moe_guard()) \
                            if guard_on else None       # (serve/loop_guard.py; a fresh one for a run again; leaves tool calls alone)
                        guards[:] = [guard] if guard is not None else []
                        sliced, got = self._sliced(prompt, left, sampling, cancel, emb, hold, stat, guard), 0
                        try:
                            for t in sliced:
                                got += t is not None
                                yield t
                            return
                        except ValueError as e:
                            if again or got or NONFINITE not in str(e):
                                raise
                            print(f"[maya] the engine's numbers went non-finite before the answer started ({e}): "
                                  "running the request again from token 0", flush=True)
                        finally:
                            sliced.close()
                def segments():
                    """attempts(), and after a blocked call (seg["next"]) the engine again on that prompt.  That prompt
                    also holds the server's own tokens (the call's result or KEEP_NOTE, a steer), which max_new - n
                    does not count: the context's room caps it too (with an unlimited max_new, prepare's room, the
                    engine rejected prompt + max_new + CTX_SLACK > context).  SEGMENT separates one call's tokens
                    from the next's: the thinking restarts' drain stops at it, and the token loop skips it."""
                    first = True
                    while True:
                        if not first:
                            yield SEGMENT               # (a continuation begins: not a token, not a heartbeat)
                        first = False
                        room = self.engine.max_context - CTX_SLACK - len(seg["prompt"])
                        l0 = getattr(self.engine, "last", None)
                        yield from attempts(seg["prompt"], max(1, min(max_new - n, room)))
                        got = getattr(self.engine, "last", None)
                        if got is not None and got is not l0:   # (its DONE: the request's figures merge every call's)
                            calls.append(got)
                        if seg["next"] is None or cancel.is_set() or self.stopping:
                            return
                        seg["prompt"], seg["next"], seg["ids"] = seg["next"], None, []

                def flush():
                    nonlocal sent_call, answered
                    for ev in pending:
                        sent_call = sent_call or ev.kind == "tool_call"
                        answered = answered or ev.kind != "reasoning"
                        yield "event", ev
                    pending.clear()

                def blocked_call():
                    """The key of the blocked call that alone ends what this engine call wrote, else None."""
                    calls = [ev for ev in pending if ev.kind == "tool_call"]
                    if sent_call or len(calls) != 1 or not calls[0].complete or \
                            any(ev.kind == "content" and ev.text.strip() for ev in pending):
                        return None
                    key = (calls[0].call.name, loop_guard.args_key(calls[0].call.arguments))
                    return key if key in blocked else None

                guard_on = self._loop_guard_on(sampling)
                salad_on = guard_on and self._qwen4moe_guard()   # (an answer that came apart: answer_salad)
                salad = False
                gen = segments()
                answered = bool(pre_events)             # any answer (text or a call) went out yet
                said_note = False                       # (a stop that already explains itself: the loop guard's)
                for ev in pre_events:                   # a required call's opening (prepare put it in the prompt)
                    yield "event", ev
                try:
                    for t in gen:
                        if t is None:                   # heartbeat while the engine is quiet
                            last_print = self._progress(last_print, stat=stat)
                            own = getattr(self.engine, "own_progress", None)   # this request's (multi: not the latest
                            pr = own() if callable(own) else getattr(self.engine, "progress", None)   # of any)
                            own_pre = getattr(self.engine, "own_prefill_tok_s", None)
                            p_rate = (own_pre() if callable(own_pre)
                                      else getattr(self.engine, "prefill_tok_s_mean", None))
                            if pr or p_rate is not None:
                                with self.status_lock:
                                    if pr:
                                        stat.progress = pr          # (this request's own prompt read: its Monitor bar)
                                    if p_rate is not None:
                                        stat.prefill_tok_s_mean = p_rate
                            yield "ping", ({"total": pr[1], "cache": pr[2], "processed": pr[0],
                                            "time_ms": round(pr[3])} if pr and len(pr) >= 4 else None)
                            continue
                        if t is LOOP_STOP:              # the loop guard ended the answer (a loop that persisted)
                            finish = "stop"
                            if held:
                                for ev in parser.feed(held):
                                    answered = answered or ev.kind != "reasoning"
                                    yield "event", ev
                                held = ""
                            for ev in parser.release():  # (Inkling's held note: the answer's text, as before)
                                answered = answered or ev.kind != "reasoning"
                                yield "event", ev
                            if not answered:             # (a model with no end-of-thinking token, still thinking)
                                said_note = True
                                yield "event", Event("content", LOOP_STOP_NOTE)
                            break
                        if t is SEGMENT:                # a continuation's first token follows: not the model's
                            continue
                        n += 1
                        if my_first is None:
                            my_first = time.time()
                        raw_ids.append(t)
                        end_think = bool(in_think and t == self.think_end_id)
                        if end_think:
                            in_think = False
                            if not nc_think and think_budget > 0 and n == think_budget + 1:
                                print(f"[maya] thinking reached its budget ({think_budget} tokens"
                                      f"{f', {soft} + {think_budget - soft} without a sentence end' if soft else ''})"
                                      ": closed, answering", flush=True)
                            elif soft and soft < n <= think_budget and \
                                    qwen4moe_chat.engine_closes_thinking(self.template, sampling,
                                                                         getattr(self.engine, "info", None)):
                                print(f"[maya] thinking reached its budget ({soft} tokens): closed at the end of a "
                                      f"sentence or line, {n - 1 - soft} tokens later; answering", flush=True)
                            # #1286: GLM closed at its budget (the hard one, or at a sentence's end past the soft
                            # one) goes on with its working in the answer and closes it again itself - that second
                            # </think> ends the thinking (OutputParser.late_close).  GLM's text tag only (DeepSeek's
                            # end is a token: #1392); MAYA_LATE_CLOSE=0 turns it off
                            if think_budget > 0 and n > (soft if soft else think_budget) and parser.quoted_think_end \
                                    and not parser.token_only_end and LATE_CLOSE:
                                parser.late_close = True
                        text, stopped = detok.push(t), False
                        if is_nc and t == self.think_open_id:
                            # NemoChonk emits [THINK]...[/THINK] even at reasoning_effort="low" (when a client asked
                            # enable_thinking=false / reasoning_effort="none"): once THINK_AGAIN puts the parser into
                            # reasoning state, in_think must be True so [/THINK] closes it instead of trapping the answer.
                            if self.think_end_id is not None:
                                in_think = True
                            text = THINK_AGAIN if parser.state != "reasoning" else ""
                        if t == self.think_end_id and parser.token_only_end:
                            # the token's own text: the tag is no one's text.  Not only when it closes the reasoning
                            # (end_think): a model that closes twice - or the answer's continuation, a reasoning that
                            # was already closed (see the last restart) - would otherwise put the tag verbatim into
                            # the answer's text (measured: 46 turns of 11-23; an 8-char piece each)
                            text = ""
                            if (thinking or is_nc or end_think) and (end_think or parser.state == "content"):
                                yield THINK_CLOSED, n      # (run(): a second close moves the text between, #1392)
                        if t in self.stop_ids and parser.state == "reasoning" and not answered and not called \
                                and not pending:
                            # a marker inside the thinking is the model's own text - it quotes the server's own markers
                            # while it works on them - not the turn's end: skip its token and go on.  At the engine's own
                            # EOS token the engine ends there, though: then the server goes on from the quote with a note
                            # as the server's (the thinking continues; the answer's own markers still end the turn, the
                            # answer's)
                            if t not in self.eos_ids:
                                continue
                            if think_resume is None or think_restarts >= THINK_RESTARTS:
                                finish = "stop"
                                break
                            think_restarts += 1
                            last = think_restarts >= THINK_RESTARTS
                            print(f"[maya] thinking: an end-of-turn marker inside it is a quote - going on with the "
                                  f"{'answer' if last else 'thinking'} ({think_restarts}. of {THINK_RESTARTS})",
                                  flush=True)
                            ids_k, thinks = think_resume
                            if last:
                                # the restarts are spent, and asking the model to think on only made it plan again
                                # (measured: 565 more tokens of the same, then EOS).  Its thinking is done - it
                                # wrote the calls it means to make in it - so the reasoning is closed here, at the
                                # model's own end-of-thinking token put in the prompt, and the turn goes on from a
                                # thinking that is closed, not one that was cut
                                for ev in parser.close_reasoning():
                                    answered = answered or ev.kind != "reasoning"
                                    yield "event", ev
                                if thinks and parser.token_only_end:
                                    yield THINK_CLOSED, n  # (closed for the model: the same as its own close)
                                if thinks and self.think_end_id is not None:
                                    ids_k = [*ids_k, self.think_end_id]
                                thinks = False
                                # the engine restarts the thinking's budget at every call, and this continuation is the
                                # answer's: a budget firing here would swap a sampled token for the think-end one, whose
                                # text no one swallows now (a literal </think> in the answer).  The keep path strips
                                # the same keys for the same reason.
                                sampling = {k: v for k, v in (sampling or {}).items()
                                            if k not in ("_think_budget", "_think_soft", "_think_open", "_think_end",
                                                         "_think_stops", "_engine_nc_soft", "_think_nc")}
                            steer = self.tok.encode(loop_guard.keep_steer(think_restarts)) if thinks else []
                            seg["next"] = list(seg["prompt"]) + seg["ids"] + ids_k + steer
                            # (reason_said stays: the restarts are one continuous thinking, and a call the model
                            # wrote in it is what the salvage at the end reads out)
                            parser, detok, held, said[:] = new_parser(thinks), Detokenizer(self.tok), "", []
                            in_think = thinks and bool(thinking) and self.think_end_id is not None
                            if last:
                                # this engine call's tail is the thinking's own (the continuation above re-reads
                                # it from its prompt): it is dropped - fed to the answer's parser, a stop token in
                                # it would end the turn before the continuation ever ran.  The drain stops at
                                # SEGMENT, so what follows is the continuation's own first token.
                                for t2 in gen:
                                    if t2 is SEGMENT:
                                        break
                            continue
                        # a marker the model wrote as its answer's text - quoted, in a code fence, a tool call's body - is
                        # not the turn's end (the stream's own parser has the same rule for calls)
                        quoted = t in self.stop_ids and t not in self.eos_ids and (
                            parser.call_opened or CALL_START in held + text or parser.in_code_after(held + text))
                        if t in self.stop_ids and not quoted:
                            finish = "stop"
                            key = blocked_call() if blocked else None
                            if key is None and keep is not None and not called and kept < loop_guard.KEEP_MAX and \
                                    (not answered or loop_guard.stops_short("".join(said), keep[2])):
                                # it would end the turn in a conversation that repeats itself: with nothing at all,
                                # or with nothing new (talk about its loop, what it said before), it goes on - the
                                # note answered, never thought about: an answer that already went out keeps its
                                # reasoning closed (the continuation opens none: #640's thinking, retracted)
                                kept += 1
                                self._kept_going(kept, "".join(said))
                                tail = "".join(said)      # the join readable: the continuation starts a new
                                join = "\n\n"[len(tail) - len(tail.rstrip("\n")):] if tail.strip() else ""
                                ids_k, thinks, _ = keep
                                if answered and thinks and self.think_end_id is not None:
                                    ids_k, thinks = [*ids_k, self.think_end_id], False
                                    sampling = {k: v for k, v in (sampling or {}).items()
                                                if k not in ("_think_budget", "_think_soft", "_think_open", "_think_end",
                                                             "_think_stops", "_engine_nc_soft", "_think_nc")}
                                steer = self.tok.encode(loop_guard.keep_steer(kept)) if thinks else []
                                seg["next"] = list(seg["prompt"]) + seg["ids"] + ids_k + steer
                                sampling = loop_guard.block_sampling(sampling, kept)
                                parser, detok, held, said[:], reason_said[:] = \
                                    new_parser(thinks), Detokenizer(self.tok), "", [], []
                                in_think = thinks and bool(thinking) and self.think_end_id is not None
                                continue
                            if key is None:
                                break
                            rep, suffix, thinks = blocked[key]
                            pending.clear()             # the call never goes out
                            called = False
                            tries[key] = tries.get(key, 0) + 1
                            self._tool_blocked(rep, tries[key])
                            # the server answers it: the call's result and a note in the prompt, and the model's next
                            # thinking starts a step away from it (never the end: it goes on until it does something
                            # else; from the 2nd time a little hotter)
                            steer = self.tok.encode(loop_guard.block_steer(rep, key[1], tries[key])) if thinks else []
                            seg["next"] = list(seg["prompt"]) + seg["ids"] + suffix + steer
                            sampling = loop_guard.block_sampling(sampling, tries[key])
                            parser, detok, held, said[:], reason_said[:] = new_parser(), Detokenizer(self.tok), "", [], []
                            in_think = bool(thinking) and self.think_end_id is not None and not getattr(self.template, "nemochonk", False)
                            continue
                        seg["ids"].append(t)
                        if parser.state == "reasoning":
                            reasoning_tokens += 1
                        elif parser.holding:
                            note_tokens += 1
                        if n_top is not None:
                            e = logprob_entry(self.tok, t, n_top)
                            if e is not None:
                                lp_wait.append(e)
                        stops = (self.stop_texts + client_stops) if parser.state != "reasoning" else []
                        if quoted:
                            # (its own token is a marker's whole text: not a marker's start.  The tail held back
                            #  from earlier tokens can no longer grow into a stop string - this token's text stands
                            #  between it and any completion - so it goes out ahead of it, not away)
                            text, held = held + text, ""
                        elif stops:
                            held += text
                            hits = [(i, s) for s, i in ((s, held.find(s)) for s in stops) if i >= 0]
                            if hits:
                                cut, s = min(hits)
                                # a marker the model wrote as its text - quoted, in a code fence, a template's docs -
                                # is not the marker: an answer about this very server's markers would end the turn there
                                # (the stream's own parser has the same rule).  The scan keeps the text
                                # and looks for a real one, on the next piece.  A client's own stop string stops
                                # wherever it is, as the API says (a closing fence, a newline in code).
                                if s not in client_stops and (parser.in_code_after(held[:cut]) or parser.call_opened
                                                              or CALL_START in held[:cut]):
                                    text, held, stopped = held, "", False
                                else:
                                    text, held, stopped = held[:cut], "", True
                                if not text:
                                    lp_wait.clear()   # (the marker's own tokens: no text of the answer)
                                matched = s if s in client_stops and s not in self.stop_texts else None
                            else:               # keep back the longest tail that could still grow into a marker
                                k = max((j for s in stops for j in range(1, len(s))
                                         if held.endswith(s[:j])), default=0)
                                text, held = held[:len(held) - k], held[len(held) - k:]
                        was = parser.state
                        evs = with_lp(parser.close_reasoning() if end_think and parser.token_only_end
                                      else parser.feed(text), was)
                        self._say_malformed(parser)
                        if note_tokens and not parser.holding:   # (the note went out: as the reasoning, or not)
                            reasoning_tokens += note_tokens if parser.noted else 0
                            note_tokens = 0
                        self._note(n, evs, stat)
                        last_print = self._progress(last_print, stat=stat)
                        for ev in evs:
                            if ev.kind == "content" and join is not None:
                                # the continuation after a keep: in the client's text it starts a new paragraph (its
                                # own leading line breaks go, the break stands - once, before its first words)
                                t = ev.text.lstrip("\n")
                                if not t:
                                    continue
                                if join:
                                    yield "event", Event("content", join)
                                join = None
                                if t != ev.text:
                                    ev = dataclasses.replace(ev, text=t)
                            if ev.kind == "content":
                                said.append(ev.text)
                                if salad_on and not salad and "<" in ev.text:
                                    salad = answer_salad("".join(said))
                            elif ev.kind == "reasoning":
                                reason_said.append(ev.text)
                            elif ev.kind == "late_close":   # (#1286: the answer's text so far was thinking)
                                reason_said += said
                                said.clear()
                            elif ev.kind == "tool_call":
                                called = True
                            if blocked and (pending or ev.kind.startswith("tool")):
                                pending.append(ev)      # (a call: held back until the answer ends)
                            else:
                                answered = answered or ev.kind != "reasoning"
                                yield "event", ev
                            if single_tool and ev.kind == "tool_call" and ev.complete:
                                stopped = True
                                break
                        if salad:                   # (the answer came apart: end it as the loop guard does)
                            said_note = True
                            answered = True
                            finish = "stop"
                            print("[maya] the answer came apart into its own think/chat markers and fragments: "
                                  "the turn ends here", flush=True)
                            yield "event", Event("content", LOOP_STOP_NOTE)
                            break
                        if stopped:
                            finish = "stop"
                            break
                    yield from flush()
                    if held:                    # the run ended on what only looked like a marker's start
                        was = parser.state
                        for ev in with_lp(parser.feed(held), was):
                            yield "event", ev
                        held = ""
                    was = parser.state          # (Inkling's held note at the answer's end: its text, as before)
                    for ev in with_lp(parser.release(), was):
                        answered = answered or ev.kind != "reasoning"
                        yield "event", ev
                    if finish == "stop" and not answered and not said_note and (reason_said or think_restarts):
                        # DeepSeek writes the call it means to make in its thinking and can end the turn there: the
                        # reasoning holds a whole <tool_call>, the answer holds nothing, and an agent client sees a
                        # turn that did nothing.  A call is read out of what the model wrote there - a fresh parser,
                        # so nothing goes out twice (this runs only when the turn emitted neither text nor a call;
                        # reason_said / think_restarts gate it to a thinking that truly happened, so a client's stop
                        # sequence on an empty answer keeps its old meaning: an empty answer, not this note)
                        salvaged = False
                        thought = "".join(reason_said)
                        # (#030/r1 §3.1) the LAST COMPLETE call the reasoning holds is the one the model
                        # meant, even when the thinking goes on past it - or is cut mid-flight by the
                        # think budget (an agent's goal loop retried its calls turn after turn because
                        # the end-of-thinking test below never saw them; the re-read takes the last
                        # call, so a draft it crossed out loses to the one it wrote after it) - and
                        # never one the loop guard just blocked (blocked's own key)
                        _closer = max(thought.rfind(CALL_END), thought.rfind("</" + DSML + " calls>"))
                        _opener = max(thought.rfind(CALL_START), thought.rfind("<" + DSML + " invoke"))
                        if not called and _closer > _opener >= 0:
                            last = None
                            for ev in new_parser(False).feed(thought):
                                if ev.kind == "tool_call":
                                    last = ev
                            if last is not None and (not blocked or (last.call.name, loop_guard.args_key(last.call.arguments)) not in blocked):
                                called, answered, salvaged = True, True, True
                                yield "event", last
                        if not salvaged:
                            if CALL_START in thought:
                                print(f"[maya] a tool call written in the thinking was not read out of it"
                                      f"{' (blocked)' if blocked else ''}: the turn ends with the note", flush=True)
                            # never end empty: an agent client retries an empty turn (the loop guard says its own line)
                            yield "event", Event("content", THINK_STOP_NOTE)
                    if cancel.is_set():
                        finish = "cancel"
                except EngineFault as e:                # (#827: the engine ended the answer itself, on an error)
                    finish = "error"
                    if e.restarts:
                        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
                        print(f"[maya] {e}. {note} The next request starts the engine again.", flush=True)
                    else:
                        print(f"[maya] {e}. The answer ends there as an error, not as its length.", flush=True)
                    raise
                except EngineDied as e:
                    finish = "error"
                    note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
                    print(f"[maya] {e}. {note} The next request starts the engine again."
                          f"{' Its log: ' + self.engine.log_path if getattr(self.engine, 'log_path', None) else ''}",
                          flush=True)
                    raise
                except ValueError as e:                 # the engine's ERR line (it may have ended after it)
                    if NONFINITE in str(e) and n > 0:
                        # an answer already under way: it ends here (what was sent stands), and the engine has
                        # dropped the conversation's state, so the next turn reads it from token 0.  It is the
                        # engine's error, not the answer's length (#827): every API reports it as its error
                        finish = "error"
                        print(f"[maya] the engine's numbers went non-finite after {n} tokens ({e}): the answer ends "
                              "there, as an error", flush=True)
                        yield from flush()
                        if held:
                            was = parser.state
                            for ev in with_lp(parser.feed(held), was):
                                yield "event", ev
                            held = ""
                        was = parser.state
                        for ev in with_lp(parser.release(), was):   # (what was written stands: Inkling's note too)
                            yield "event", ev
                        raise EngineFault(f"the engine's numbers went non-finite after {n} tokens ({e}); the answer "
                                          "was cut there (not the token limit)") from e
                    else:
                        finish = "error"
                        print(f"[maya] the engine reported an error: {e}", flush=True)
                        if getattr(e, "body", None):                    # (a malformed tool call: the whole of it, #613)
                            print(f"[maya] the malformed tool call, whole ({len(e.body)} characters): {e.body!r}", flush=True)
                        raise
                finally:
                    gen.close()                         # STOP+drain to THIS request's DONE while still holding the
                    #                                     fifo, so a stop-token break can't leave the shared engine
                    #                                     queue mid-drain for the next request to read as its own DONE
        except GeneratorExit:                           # the client disconnected mid-stream
            finish = "disconnect"
            raise
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
            book = None                                 # (the savings' count: after the lock, it writes a file)
            with self.status_lock:
                self.current_requests.discard(stat)
                stat.holding = False
                if stat in self.live_requests:
                    self.live_requests.remove(stat)
                if counted:
                    # only this request's DONE counts: same object means no DONE arrived (death, error, disconnect);
                    # over all its engine calls (#1058: a continuation's DONE alone read the whole answer as cached)
                    last_obj, last = getattr(self.engine, "last", None), {}
                    if last_obj is not (before if before is not None else engine_last0):
                        if last_obj is not None and (not calls or calls[-1] is not last_obj):
                            calls.append(last_obj)      # (the last call, closed before segments() saw its end)
                        last = merge_calls(calls) if calls else dict(last_obj or {})
                        if (last.get("prompt_tokens") or 0) > len(ids):
                            last = own_prompt_figures(last, len(ids))
                    started = my_started
                    loaded = str((getattr(self.engine, "info", {}) or {}).get("cvec", 0)) not in ("0", "", "None")
                    hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                    row = {
                        "projection": (sampling or {}).get("experimental_speed_projection") is not False
                        if loaded else None,
                        "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                        "id": stat.id, "switch_s": stat.switch_s, "load_s": stat.load_s,
                        "api": (sampling or {}).get("_api"), "model": stat.model,
                        "prefill_tok_s": round((len(ids) - (last.get("reused") or 0)) / (last["prompt_ms"] / 1000), 1)
                        if last.get("prompt_ms") and len(ids) > (last.get("reused") or 0) else None,
                        "prompt_tokens": len(ids), "reused": last.get("reused"), "output_tokens": n,
                        "engine_generated": last.get("generated"),
                        "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                        "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                        if n and last.get("generated") and last.get("decode_ms") else None,
                        "hit_rate": hit_rate,
                        # the drafts offered and kept (the engine's DONE line; None: it reported none)
                        "drafts_offered": last.get("drafts_offered"), "drafts_accepted": last.get("drafts_accepted"),
                        "drafts_kept": last.get("drafts_accepted"),   # (issue #590's name for the kept drafts)
                        "spec_off": stat.spec_off,
                        # the drafts' split, when the engine's DP line reported it (issue #590)
                        **({dst: last[src] for src, dst in (
                            ("dspark_accepted", "dspark_kept"), ("dspark_offered", "dspark_offered"),
                            ("lookup_accepted", "lookup_kept"), ("lookup_offered", "lookup_offered"),
                            ("lookup_rounds", "lookup_rounds"), ("draft_positions", "draft_positions"))
                            if src in last}),
                        "loop_guard": guards[0].summary() if guards and guards[0].events else None}
                    if stat.prompt_excerpt is not None:
                        row['prompt'] = stat.prompt_excerpt
                    self.history.append(row)
                    t = self.totals
                    self._note_peak(row["decode_tok_s"], n, started)
                    t["requests"] += 1
                    t["prompt_tokens"] += len(ids)
                    t["reused"] += last.get("reused") or 0
                    t["output_tokens"] += n
                    book = (len(ids), last.get("reused") or 0, n, (sampling or {}).get("_usage"))
                    t["prompt_ms"] += last.get("prompt_ms") or 0.0
                    t["decode_ms"] += last.get("decode_ms") or 0.0
                    # the drafts (their DP split too, when the engine reported it): the stat dashboard reads these
                    for k in ("drafts_accepted", "drafts_offered", "dspark_accepted", "dspark_offered",
                              "lookup_accepted", "lookup_offered", "lookup_rounds"):
                        if last.get(k) is not None:
                            t[k] = t.get(k, 0) + last[k]
                    fresh = getattr(self.engine, "last", None)
                    if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                        timings = request_timings(len(ids), n, last)
                        self.last_timings = dict(timings, at=int(time.time())) if timings else None
                    self.last_request_at = time.time()
                    now = time.time()
                    el = now - my_started
                    ft = my_first
                    # the engine's decode clock when there is one (the Monitor's row); else the tokens after the first
                    # over the time since it - `n / span` read a one-token answer as thousands of tok/s
                    rate = last["generated"] / (last["decode_ms"] / 1000) if n and last.get("generated") and \
                        last.get("decode_ms") else (n - 1) / (now - ft) if ft and n > 1 and now > ft else 0.0
                    hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                    print(f"[maya] done: {n} tokens in {el:.0f} s ({rate:.1f} tok/s) "
                          f"({finish}, cancel={cancel.is_set()}){hit_msg}", flush=True)
                    if os.environ.get("MAYA_DEBUG") and raw_ids:
                        print(f"[maya] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                if queued:                              # never started (a cancel, an error while waiting): not waiting now
                    self.status["queued"] -= 1
                if hold[1]:
                    hold[1] = False
                    self.active -= 1
                self.status["busy"] = self.active > 0
                self._sync_latest_locked()
            if book is not None and self.savings is not None:
                self.savings.add(*book[:3], who=book[3])
        was = parser.state
        for ev in with_lp(parser.finish(), was):
            yield "event", ev
        self._say_malformed(parser)
        yield "done", {"finish": finish, "completion_tokens": n, "reasoning_tokens": reasoning_tokens,
                       "reused": (timings or {}).get("cache_n", 0),
                       "timings": timings, "stop_sequence": matched if finish == "stop" else None}


CALL_SUMS = ("generated", "decode_ms", "drafts_accepted", "drafts_offered", "hits", "lookups",
             "dspark_accepted", "dspark_offered", "lookup_accepted", "lookup_offered", "lookup_rounds")


def merge_calls(calls: list[dict]) -> dict:
    """One request's figures over its engine calls (its DONE lines, in order): fair slices, the loop guard's and the
    thinking budget's continuations, and the calls after a blocked tool call, a keep or a thinking resume (#1058) - each
    later call's prompt is the request's prompt plus what was written, all of it in the conversation cache, and its
    DONE counts only its own tokens.  The prompt's figures are the first call's (prompt_tokens, reused and prompt_ms:
    the request's own prompt read, so prefill_tok_s and the timings keep one scope); the tokens written, the decode
    time, the drafts and the expert-cache lookups are summed (a key only when every call reported it)."""
    if not calls:
        return {}
    first, merged = calls[0], dict(calls[-1])
    for k in ("prompt_tokens", "reused", "prompt_ms"):
        if k in first:
            merged[k] = first[k]
        else:
            merged.pop(k, None)
    if len(calls) > 1:
        for k in CALL_SUMS:
            if all(k in c for c in calls):
                merged[k] = sum(c[k] for c in calls)
        merged.pop("draft_positions", None)   # per-slice arrays do not merge into one request's
    return merged


def own_prompt_figures(last: dict, n_prompt: int) -> dict:
    """A request's figures when its last engine call went on from what it had written (after the loop guard or a fair
    slice): that call's prompt was the request's prompt plus the tokens kept, all of them in the conversation cache,
    so its prompt_tokens and reused count those too - a guarded answer reported 5,919 cached tokens of a 246-token
    prompt.  The request's own: its prompt, and what the cache held of it (the call's reused less the kept tokens)."""
    extra = int(last.get("prompt_tokens") or 0) - n_prompt
    reused = max(0, min(n_prompt, int(last.get("reused") or 0) - max(0, extra)))
    return dict(last, prompt_tokens=n_prompt, reused=reused)


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (StrataEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives its rate, as /metrics does
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported them
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set MAYA_DEBUG=1 to enable."""
    if not os.environ.get("MAYA_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[maya] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
MCP_LIMIT_NOTE = ("Not run: this answer has used its {n} rounds of tool calls. Answer the user now from the earlier "
                  "results, and say what is still unknown.")


def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times, then once more
    with MCP_LIMIT_NOTE as the result of the calls it still wrote, so the turn ends in an answer.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's)."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done, final = 0, 0, None, False
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and done["finish"] == "stop" and not cancel.is_set()
        capped = run_them and rounds >= max_rounds
        if capped and not final:
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
        if not run_them or capped:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            if not capped or final:
                break
            # At the limit the model still wants tools: its calls get a note in place of a result and it writes one
            # more answer from what it has (the same tools stay in the prompt, so the cached prefix is reused).
            # Calls in that last answer are not run.
            final = True
        rounds += 1
        results = [MCP_LIMIT_NOTE.format(n=max_rounds)] * len(calls) if final else []
        for c in [] if final else calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[maya] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r["text"])
            yield "mcp", {"event": "result", "id": c.id, **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        deepseek = getattr(svc.template, "deepseek", False)
        messages.append({"role": "assistant", "content": "".join(text) if deepseek else "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning) if deepseek else "".join(reasoning).strip()}
                            if reasoning else {}),
                         "tool_calls": [{"id": c.id, "function": {"name": c.name, "arguments": c.arguments}}
                                        for c in calls]})
        messages += [{"role": "tool", "tool_call_id": c.id, "content": r} for c, r in zip(calls, results)]
        # a required tool call applies to the first answer only: after the tools ran, the model answers freely
        kw = {k: v for k, v in kw.items() if k not in ("_force_tool", "_prefill", "_blocked", "_starts")}
        sampling = {k: v for k, v in (sampling or {}).items() if k not in ("_prefill", "_starts")}
        ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, guard=svc._loop_guard_on(sampling))
        sampling["_blocked"] = kw.get("_blocked")
        sampling["_think_resume"] = kw.get("_think_resume")
        sampling["_think_max"] = kw.get("_think_max")          # (GLM-5.3: Max's long budget, Service.asked_max)
        sampling["_think_after"] = kw.get("_think_after")      # (Inkling 2: what may follow a closed thinking)
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


# ------------------------------------------------------------------------------------------------ OpenAI
def json_from_text(text: str) -> str:
    """The JSON in an answer that was asked for JSON: the answer itself when it parses, else the inside of its first
    code fence, else the first object or array in it; the text as it was when none parses."""
    s = text.strip()
    candidates = [s]
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S)
    if fence:
        candidates.append(fence.group(1).strip())
    for c in candidates:
        try:
            json.loads(c)
            return c
        except ValueError:
            pass
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", s):
        try:
            _, end = dec.raw_decode(s, m.start())
            return s[m.start():end]
        except ValueError:
            continue
    return text


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, which only the web app reads."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": svc.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    # response_format json_object / json_schema: the answer is held and its JSON sent alone at the end (Strata #762)
    rf = req.get("response_format")
    json_mode = isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema")
    held, held_lp = [], []
    # logprobs (a request that asks): a text chunk's choice carries its tokens' entries - OpenAI's `content` for the
    # answer, and `reasoning_content` (as the delta's field of that name) for the reasoning
    want_lp = logprobs_asked(req) is not None

    def text_chunk(delta, entries, key="content"):
        c = chunk(delta)
        if want_lp:
            lp = {"content": [], "refusal": None}
            lp[key] = list(entries or [])
            c["choices"][0]["logprobs"] = lp
        return c

    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel):
        # ^ kind "ping": x carries the prompt's progress (total, cache, processed, time_ms) while the engine reads,
        #   or None while this request just waits (queued again, an MCP round's engine work)
        if kind == "ping":
            if req.get("return_progress") and req.get("stream") and isinstance(x, dict):
                c = chunk({})
                c["prompt_progress"] = x          # llama.cpp's field: the prompt read's progress, for a client's bar
                yield c
            else:
                yield None
        elif kind == "mcp":
            c = chunk({})
            c["strata_mcp"] = x
            yield c
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                yield text_chunk({"reasoning_content": ev.text}, ev.logprobs, "reasoning_content")
            elif ev.kind == "content" and ev.text:
                if json_mode:
                    held.append(ev.text)
                    held_lp += ev.logprobs or []
                    continue
                yield text_chunk({"content": ev.text}, ev.logprobs)
            elif ev.kind == "late_close":
                # #1286: the text so far was the thinking, closed late by the model itself.  Held JSON-mode text goes
                # out as reasoning; a whole reply (openai_collect) moves what it has; a stream already sent it
                if json_mode and held:
                    yield text_chunk({"reasoning_content": "".join(held)}, held_lp, "reasoning_content")
                    held.clear()
                    held_lp = []
                elif not req.get("stream"):
                    c = chunk({})
                    c["maya_late_close"] = True
                    yield c
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], **ev.call.to_openai(arguments="")}]})
            elif ev.kind == "tool_args":
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                continue
            elif ev.kind == "tool_call":
                yield chunk({"tool_calls": [{"index": calls, **ev.call.to_openai()}]})
                calls += 1
        else:
            if held:
                yield text_chunk({"content": json_from_text("".join(held))}, held_lp)
            finish = "tool_calls" if calls and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            last = chunk({}, finish)
            pt = x.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
            last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                             "total_tokens": pt + x["completion_tokens"],
                             # the part of the prompt the conversation cache already held (OpenAI's field)
                             "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            yield last


def carry_embeddings(local, path, chunks):
    """`Service.embeddings` is thread-local (the request thread prepares the prompt and sets the image embeddings
    file).  A strata_resume answer runs its chunks on the job thread, which would see no file: the image's place
    in the prompt then went to the engine as plain pad tokens and the model answered about a black / blank picture."""
    local.path = path                                  # runs on the thread that first pulls from the generator
    yield from chunks


def watch_client(handler, cancel: threading.Event, every: float = 0.5) -> None:
    """A request's client watched on its own thread (#314): an API request writes nothing while it waits in the queue,
    and a non-streamed one nothing until its answer is done, so a client that timed out or went away was only noticed
    at its first write - queued requests nobody waited for any more piled up for hours, and each then ran its whole
    answer.  A connection the client closed (or reset) reads as end-of-file: `cancel` is set, the request leaves the
    queue (or its engine work stops).  Data the client sent meanwhile (its next request on a kept-alive connection) is
    not an end.  The watch ends with the request's cancel, the connection, or the next request on that connection
    (one watch a connection)."""
    import select
    import socket
    conn, token = handler.connection, object()
    handler._client_watch = token

    def watch():
        while not cancel.wait(every) and getattr(handler, "_client_watch", None) is token:
            try:
                ready, _, _ = select.select([conn], [], [], 0)
                if ready and conn.recv(1, socket.MSG_PEEK) == b"":
                    cancel.set()
                    return
            except ConnectionError:                     # (reset by the client: gone)
                cancel.set()
                return
            except (OSError, ValueError):               # (closed by this server: the request is done)
                return
    threading.Thread(target=watch, name="client-watch", daemon=True).start()


class StreamJob:
    """A web-app answer that outlives its connection (the request's `strata_resume`): a thread runs its chunks into
    `items` and any reader streams them from an index (GET /v1/strata/stream?id=&from=), so a phone whose screen
    sleeps mid-answer reconnects and carries on instead of losing it.  Only POST /v1/strata/cancel (the app's Stop)
    cancels it - a dropped connection, or nobody reading it for hours, does not: it runs to its end, and the page
    takes the whole of it up whenever it comes back (JOBS keeps it for a day after it ends)."""

    def __init__(self, jid: str, chunks, cancel: threading.Event, *, release=None):
        self.id, self.cancel = jid, cancel
        self.items: list = []
        self.done, self.ended = False, None
        self.readers = 0
        self.cv = threading.Condition()
        self.log, self.flushed = job_file(jid), time.time()   # its chunks on disk too: a restart keeps the answer
        threading.Thread(target=self._run, args=(chunks, release), daemon=True, name="strata-job").start()

    @classmethod
    def restored(cls, jid: str, items: list, ended: float) -> "StreamJob":
        """An answer read back from its file after a restart: complete, nothing runs."""
        job = cls.__new__(cls)
        job.id, job.cancel, job.items = jid, threading.Event(), items
        job.done, job.ended, job.readers, job.cv = True, ended, 0, threading.Condition()
        job.log = None
        return job

    def reader(self, on: bool):
        with self.cv:
            self.readers += 1 if on else -1

    def _add(self, c):
        with self.cv:
            self.items.append(c)
            self.cv.notify_all()
        self._log(c)

    def _run(self, chunks, release=None):
        try:
            for c in chunks:
                if c is not None:                      # heartbeats: each reader writes its own
                    self._add(c)
        except EngineDied as e:
            self._add({"error": {"type": "server_error", "message": died_text(e)}})
        except Exception as e:  # noqa: BLE001 - the engine's ERR after the stream started, or anything else
            self._add({"error": {"type": "server_error", "message": str(e)}})
        finally:
            with self.cv:
                self.done, self.ended = True, time.time()
                self.cv.notify_all()
            try:
                self._log({"_done": self.ended}, close=True)
            finally:
                if release is not None:
                    release()

    def _log(self, c, close: bool = False):
        """One chunk to the answer's file (flushed every 2 s and at the end); a disk that fails only stops the file."""
        if self.log is None:
            return
        try:
            self.log.write(json.dumps(c, ensure_ascii=False) + "\n")
            if close or time.time() - self.flushed > 2:
                self.log.flush()
                self.flushed = time.time()
            if close:
                self.log.close()
                self.log = None
        except (OSError, ValueError, TypeError):
            with contextlib.suppress(OSError, ValueError):
                self.log.close()
            self.log = None

    def wait(self, n: int, timeout: float):
        """The items from index n (waiting up to `timeout` for one) and whether the answer is complete."""
        with self.cv:
            if len(self.items) <= n and not self.done:
                self.cv.wait(timeout)
            return self.items[n:], self.done


JOBS: dict[str, StreamJob] = {}
JOBS_LOCK = threading.Lock()


JOB_KEEP_S = 86400   # a finished web-app answer stays this long for a page that comes back to it (a phone, next day)
JOB_KEEP_N = 32      # and at most this many finished ones (the oldest go first; a running one is never dropped)


JOBS_DIR: Path | None = None   # the answers' files (answers/ beside the config); None: in RAM only
JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
RESTARTED = "Maya restarted before this answer ended; this is what it had written."


def job_file(jid: str):
    """A new answer's file, open for appending (None without a folder, or if it cannot be opened)."""
    if JOBS_DIR is None or not JOB_ID.fullmatch(jid):
        return None
    try:
        return open(JOBS_DIR / f"{jid}.jsonl", "w", encoding="utf-8")
    except OSError:
        return None


def _jobs_forget(jid: str) -> None:
    JOBS.pop(jid, None)
    if JOBS_DIR is not None and JOB_ID.fullmatch(jid):
        with contextlib.suppress(OSError):
            (JOBS_DIR / f"{jid}.jsonl").unlink()


def jobs_load(folder: Path) -> int:
    """The answers of the last day back from their files after a (re)start, so a page that comes back to one still
    gets it; one that was running when the server stopped ends with a note saying so.  Older files are deleted."""
    global JOBS_DIR
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        return 0
    JOBS_DIR, now, found = folder, time.time(), []
    for f in folder.glob("*.jsonl"):
        try:
            mtime = f.stat().st_mtime
            if now - mtime > JOB_KEEP_S or not JOB_ID.fullmatch(f.stem):
                f.unlink()
                continue
            items, ended = [], None
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    c = json.loads(line)
                except ValueError:
                    break                                  # (a line cut by the stop)
                if isinstance(c, dict) and "_done" in c:
                    ended = c["_done"]
                    break
                items.append(c)
            if ended is None:
                items.append({"error": {"type": "server_error", "message": RESTARTED}})
                ended = mtime
            found.append(StreamJob.restored(f.stem, items, float(ended)))
        except (OSError, ValueError, TypeError):
            continue
    with JOBS_LOCK:
        for job in sorted(found, key=lambda j: j.ended)[-JOB_KEEP_N:]:
            JOBS[job.id] = job
        for job in sorted(found, key=lambda j: j.ended)[:-JOB_KEEP_N]:
            _jobs_forget(job.id)
    return min(len(found), JOB_KEEP_N)


def jobs_put(job: StreamJob) -> None:
    """Keeps the running answers and the finished ones of the last day (at most JOB_KEEP_N).  A running answer is
    never cancelled here: only the page's Stop ends one early."""
    with JOBS_LOCK:
        now = time.time()
        for k in [k for k, j in JOBS.items() if j.done and now - (j.ended or now) > JOB_KEEP_S]:
            _jobs_forget(k)
        done = sorted((j for j in JOBS.values() if j.done), key=lambda j: j.ended or now)
        while done and len(done) >= JOB_KEEP_N:
            _jobs_forget(done.pop(0).id)
        JOBS[job.id] = job


def openai_collect(chunks, logprobs: bool = False) -> dict:
    """The chunks as one chat.completion; `logprobs` (the request asked): the choice's logprobs, every text chunk's
    entries in order - OpenAI's `content`, and `reasoning_content` when there was reasoning."""
    content, reasoning, by_index, last, mcp = [], [], {}, None, []
    lp_content, lp_reasoning = [], []
    for c in chunks:
        if c is None or c.get("prompt_progress"):  # a heartbeat, a prompt-progress chunk: not answer content
            continue
        if c.get("strata_mcp"):
            mcp.append(c["strata_mcp"])
        if c.get("maya_late_close"):              # (#1286: the answer's text so far was the thinking)
            reasoning += content
            content.clear()
            lp_reasoning += lp_content
            lp_content = []
            continue
        lp = c["choices"][0].get("logprobs") or {}
        lp_content += lp.get("content") or []
        lp_reasoning += lp.get("reasoning_content") or []
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            if tc.get("namespace") is not None:
                cur["namespace"] = tc["namespace"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    if mcp:
        msg["strata_mcp"] = mcp
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last["usage"]}
    if logprobs:
        out["choices"][0]["logprobs"] = {"content": lp_content, "refusal": None,
                                         **({"reasoning_content": lp_reasoning} if lp_reasoning else {})}
    if last.get("timings"):
        out["timings"] = last["timings"]
    return out


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    streamed = set()
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel):
        if kind == "ping":
            yield None
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
        else:
            if open_kind is not None:
                yield close()
            stop = "tool_use" if used_tool and x["finish"] == "stop" else \
                "stop_sequence" if x.get("stop_sequence") else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
            # the final counts, Anthropic's way: input_tokens leaves out what the conversation cache already held,
            # which is cache_read_input_tokens (message_start could only say the whole prompt)
            reused = min(x.get("reused") or 0, len(ids))
            yield "message_delta", {"type": "message_delta", "delta": {"stop_reason": stop,
                                                                       "stop_sequence": x.get("stop_sequence")},
                                    "usage": {"input_tokens": len(ids) - reused, "cache_read_input_tokens": reused,
                                              "output_tokens": x["completion_tokens"]}}
            yield "message_stop", {"type": "message_stop"}


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            b["input"] = json.loads(b.pop("_json") or "{}")
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
    msg["content"] = blocks
    return msg


# ------------------------------------------------------------------------------------------------ HTTP
def _backlog() -> int:
    try:
        return max(5, int(os.environ.get("MAYA_HTTP_BACKLOG") or 256))
    except ValueError:
        return 256


def request_timeout() -> float:
    """Seconds one socket read or write may wait (a client that sends half a request and nothing more must not hold a
    thread for ever): 300 by default, MAYA_REQUEST_TIMEOUT_S changes it.  Per operation: a long answer that writes
    nothing while it thinks is not cut."""
    try:
        s = float(os.environ.get("MAYA_REQUEST_TIMEOUT_S", "0"))
    except ValueError:
        s = 0.0
    return s if s > 0 else 300.0


def body_limit() -> int:
    """The most a request body may hold, in bytes (it is read into memory): 256 MiB, a million-token conversation with
    room to spare; MAYA_MAX_BODY_MIB changes it.  A larger one is answered 413 before it is read (Strata #893)."""
    try:
        mib = int(os.environ.get("MAYA_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return (mib if mib > 0 else 256) << 20


class BadBody(Exception):
    """A request body that cannot be read (a bad Content-Length, a malformed or oversized chunked body)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def key_list(value) -> list[str]:
    """The API keys the server accepts (Strata #1344): llama.cpp's form, several separated by commas ("k1,k2"), or a
    list in the config ("api_key": ["k1", "k2"], for a key that contains a comma)."""
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        return [str(k) for k in value if str(k)]
    return [k.strip() for k in str(value).split(",") if k.strip()]


def parse_cors_origins(value) -> list[str]:
    """The config's "cors_origins": a list of page origins such as "http://127.0.0.1:8090" (or ["*"]) -> the list
    without trailing slashes; missing or empty = none (no CORS headers at all).  A ValueError says what is wrong."""
    if value is None or value == "":
        return []
    if not isinstance(value, list) or not all(isinstance(o, str) and o.strip() for o in value):
        raise ValueError('"cors_origins" must be a list of origins like "http://127.0.0.1:8090" (or ["*"])')
    return [o.strip().rstrip("/") for o in value]


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
        answer_started = False                              # a malformed request's 400 only replaces an answer not begun
        timeout = request_timeout()

        def log_message(self, fmt, *args):
            pass

        def send_response(self, code, message=None):
            self.answer_started = True
            super().send_response(code, message)

        def _body(self) -> bytes:
            """The request body: Content-Length checked first (a bad one is a 400, one over body_limit() a 413 before
            anything is read), or a Transfer-Encoding: chunked one from a relay that does not buffer it."""
            limit = body_limit()
            te = self.headers.get("Transfer-Encoding", "") or ""
            if te.split(",")[-1].strip().lower() == "chunked":
                parts, total = [], 0
                while True:
                    line = self.rfile.readline(1025)
                    try:
                        size = int(line.split(b";", 1)[0].strip(), 16)
                    except ValueError:
                        raise BadBody(400, "malformed chunked request body") from None
                    if size < 0 or not line.endswith(b"\n"):
                        raise BadBody(400, "malformed chunked request body")
                    if size == 0:
                        for _ in range(64):                  # the trailers, up to the blank line
                            if self.rfile.readline(8193).strip() == b"":
                                break
                        return b"".join(parts)
                    total += size
                    if total > limit:
                        self.close_connection = True
                        raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                           "(MAYA_MAX_BODY_MIB raises the limit)")
                    piece = self.rfile.read(size)
                    if len(piece) != size or self.rfile.read(2) != b"\r\n":
                        raise BadBody(400, "malformed chunked request body")
                    parts.append(piece)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True                 # not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(MAYA_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            if code == 503:
                self.send_header('Retry-After', '30')
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _llamacpp_model(self, op: str):
            """llama.cpp's /models/load and /models/unload: Open WebUI's Models page (load / switch)."""
            if not getattr(svc, "model_management", False):
                self._json(404, {"error": {"message": "model management is off (remove \"model_management\": false, or "
                                                      "MAYA_MODEL_MANAGEMENT=1, turns it on)"}})
                return
            try:
                body = json.loads(self._body().decode() or "{}")
            except Exception:  # noqa: BLE001 - no body: the running model
                body = {}
            name = (body or {}).get("model") or svc.model
            if svc.residency:
                p = model_api.find_config(svc.models_root(), name, live_alias=(svc.model, svc.config_path))
                if not p:
                    return self._json(404, {'error': {'message': 'model not found'}})
                if not self._mapi_gate(manage=True):
                    return
                g = svc.residency
                if op == 'load':
                    svc.validate_load(p)
                    with g.cv:
                        if g.state != 'ready' or p.name != g.current:
                            g.load(p.name)
                    if g.wait() != p.name:
                        return self._json(409, {'error': 'superseded by another load'})
                elif g.state == 'loading' or g.active:
                    return self._json(409, {'error': 'model busy'})
                elif not svc._is_running(p):
                    return self._json(200, {'model': name, 'status': {'value': 'unloaded'}})
            elif name != svc.model:
                other = model_api.find_config(svc.models_root(), name)
                if op == "load" and other is not None:    # another installed model: the swap (a load on request)
                    self._mapi_target(name)
                    return
                self._json(404, {"error": {"message": "model not found"}})
                return
            if op == "unload":
                state = svc.unload()
                if state == "busy":
                    self._json(409, {"error": {"message": "a request is running or waiting; unload when idle"}})
                elif state == "unsupported":
                    self._json(400, {"error": {"message": "this engine cannot unload"}})
                else:
                    self._json(200, {"model": name, "status": {"value": "unloaded"}})
                return
            if hasattr(svc.engine, "alive") and svc.engine.alive():
                self._json(200, {"model": name, "status": {"value": "loaded"}})
                return
            if not svc.fifo.acquire(blocking=True):
                self._json(503, {"error": {"message": "the engine has no free place to start"}})
                return
            try:
                svc.ensure_engine()
            except Exception as e:  # noqa: BLE001 - the reason goes back to the caller
                self._json(503, {"error": {"message": f"the engine did not start: {e}"}})
                return
            finally:
                svc.fifo.release()
            self._json(200, {"model": name, "status": {"value": "loaded"}})

        # ------------------------------------------------------------ the model API (serve/model_api.py)
        def _mapi_gate(self, manage: bool = False) -> bool:
            """Model management on, the API key given when one is set; `manage` (pull, delete, swap): without a key only
            from this PC - nobody else on the network may download or delete models."""
            if not getattr(svc, "model_management", False):
                self._json(404, {"error": "model management is off (remove \"model_management\": false, or "
                                          "MAYA_MODEL_MANAGEMENT=1, turns it on)"})
                return False
            if manage and not svc.api_key:
                ip = self.client_address[0] if self.client_address else ""
                if ip not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
                    self._json(403, {"error": "set an API key to download, delete or switch models over the network"})
                    return False
            return True

        def _mapi_json(self) -> dict:
            req = json.loads(self._body() or b"{}")
            if not isinstance(req, dict):
                raise ValueError("the request body must be a JSON object")
            return req

        def _mapi_ps(self) -> dict:
            loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
            out = []
            run = next((m for m in svc.model_listing() if m["running"]), None)
            lock = getattr(svc, "_engine_start", None)
            starting = run is not None and loaded and lock is not None and lock.locked()   # (the weights are loading)
            if run is not None and loaded and not starting:
                out.append(model_api.ps_entry(run, svc.expires_at(), 0))
            res = {"models": out}
            restart = getattr(svc, "model_restart", None)
            if restart:
                res["loading"] = {"model": model_api.public_name(Path(restart["to"])) + ":latest", "since": restart["started"]}
            elif starting:
                res["loading"] = {"model": model_api.public_name(Path(run["file"])) + ":latest", "since": time.time()}
            elif run is not None and not loaded:
                res["unloaded"] = model_api.public_name(Path(run["file"])) + ":latest"
            return res

        def _mapi_get(self, path: str):
            if not self._mapi_gate():
                return
            if path == "/api/version":
                self._json(200, {"version": "0.0.0-maya"})
            elif path == "/api/tags":
                self._json(200, {"models": [model_api.tags_entry(m) for m in svc.model_listing()]})
            elif path == "/api/ps":
                self._json(200, self._mapi_ps())
            elif path == "/api/catalog":
                run = models.read(Path(svc.config_path)) if svc.config_path else None   # (its backend: the files offered)
                self._json(200, {"models": model_pull.catalog(svc.models_root(), cfg=run), "pull": svc.pull_slot().snapshot(),
                                 "restarts": bool(os.environ.get("MAYA_RESTART_ON_UPDATE"))})
            elif path == "/api/pull/status":
                self._json(200, {"pull": svc.pull_slot().snapshot()})

        def _mapi_post(self, path: str):
            try:
                req = self._mapi_json()
                if path == "/api/show":
                    name = req.get("model") or req.get("name")
                    p = model_api.find_config(svc.models_root(), name)
                    if p is None:
                        self._json(404, {"error": f"model '{name}' not found"})
                        return
                    d = models.describe(p, svc.config_path)
                    plan = models.delete_plan(svc.models_root(), p) if req.get("verbose") else None
                    self._json(200, model_api.show_entry(d, plan))
                elif path == "/api/pull":
                    if self._mapi_gate(manage=True):
                        self._pull(req)
                elif path == "/api/pull/cancel":
                    if self._mapi_gate(manage=True):
                        self._json(200, {"cancelled": svc.pull_slot().cancel()})
                elif path == "/api/delete":
                    if self._mapi_gate(manage=True):
                        self._mapi_delete(req)
                elif path in ("/api/chat", "/api/generate"):
                    self._mapi_chat(path.rsplit("/", 1)[1], req)
            except ValueError as e:
                if self.answer_started:
                    raise
                self._json(400, {"error": str(e)})

        def _mapi_delete(self, req: dict):
            name = req.get("model") or req.get("name")
            try:
                out = svc.delete_installed(name)
            except KeyError:
                self._json(404, {"error": f"model '{name}' not found"})
                return
            except (ValueError, OSError) as e:
                self._json(409, {"error": str(e)})
                return
            self._json(200, {"status": "success", "freed": out["freed"]})

        def _pull(self, req: dict):
            name = req.get("model") or req.get("name")
            slot = svc.pull_slot()
            try:
                pull = slot.current if slot.busy() and str(name or "").removesuffix(":latest").lower() == slot.current.id \
                    else slot.start(name, models.read(Path(svc.config_path)) if svc.config_path else None)
            except ValueError as e:
                self._json(409 if slot.busy() else 400, {"error": str(e)})
                return
            if req.get("detach"):                            # (the Models page: starts it, then polls /api/pull/status)
                self._json(202, {"pull": pull.snapshot()})
                return
            if req.get("stream") is False:
                last = None
                for last in model_pull.ndjson_events(pull, 1.0):
                    pass
                self._json(200 if last and "error" not in last else 500, last or {"status": "success"})
                return
            self._ndjson_start()
            try:
                for ev in model_pull.ndjson_events(pull, 1.0):
                    self.wfile.write((json.dumps(ev) + "\n").encode())
                    self.wfile.flush()
            except OSError:
                pass                                         # (the download goes on without the client)

        def _ndjson_start(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.answer_started = True

        def _legacy_mapi_target(self, name) -> bool:
            """The model a chat / generate names: True when it is the one running (or none named); otherwise the answer
            is sent - 404, or the swap to that installed model (Maya starts again with it: a 503 + Retry-After says so)."""
            run = next((m for m in svc.model_listing() if m["running"]), None)
            if not name or run is None:
                return True
            p = model_api.find_config(svc.models_root(), name)
            if p is None:
                self._json(404, {"error": f"model '{name}' not found, try pulling it first"})
                return False
            if p.name == run["file"]:
                return True
            if not self._mapi_gate(manage=True):
                return False
            if not getattr(svc, "model_restart", None):
                if not os.environ.get("MAYA_RESTART_ON_UPDATE"):
                    self._json(409, {"error": f"{p.name} is installed, but this server was not started by maya.sh or "
                                              "START-MAYA.bat, so it cannot switch models itself: start it with that model"})
                    return False
                try:
                    svc.switch_model(p.name)
                except ValueError as e:
                    self._json(409, {"error": str(e)})
                    return False
            body = json.dumps({"error": f"loading model {model_api.public_name(p)}: Maya starts again with it (a big model "
                                        "takes minutes); retry this request, GET /api/ps shows when it is loaded",
                               "loading": model_api.public_name(p) + ":latest"}).encode()
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "30")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return False

        def _mapi_target(self, name, strict=True, display_api=None):
            if svc.residency is None:
                return self._legacy_mapi_target(name) if strict else True
            # #1830: canonical config id or alias. Unknown OpenAI names follow the newest load.
            if not svc.config_path:
                return True
            # Inference's legacy model field is advisory with management disabled.
            p = (model_api.find_config(svc.models_root(), name, live_alias=(svc.model, svc.config_path))
                 if strict or getattr(svc, "model_management", False) else None)
            if name and p is None and strict:
                self._json(404, {'error': f'model {name} not found'})
                return False
            def check_load():
                # Checked under the admission lock, not against the resident at HTTP entry:
                # an administrator may switch it while this ticket is waiting.
                if p and not svc._is_running(p):
                    if not self._mapi_gate(manage=True):
                        raise LoadDenied()
                    svc.validate_load(p)
            if svc.residency:
                cancel = threading.Event()
                watch_client(self, cancel, every=.1)
                self._leases.callback(cancel.set)
                observation = None
                if display_api is not None:
                    cfg = models.read(p) if p else {}
                    with svc.status_lock:
                        observation = {"id": next(_REQ_IDS), "api": display_api,
                                       "model": (cfg.get("model_name") or p.stem) if p else None}
                try:
                    self._leases.enter_context(svc.residency.admit(
                        cancel, p.name if p else None, observation, check_load=check_load))
                except LoadDenied:
                    return False
                self._monitor_admission = observation
            return True

        def _mapi_chat(self, kind: str, req: dict):
            """/api/chat and /api/generate through the same pipeline as /v1/chat/completions."""
            if not self._mapi_gate():
                return
            if not self._mapi_target(req.get("model"), display_api="openai"):
                return
            if kind == "chat":
                check_messages(req)   # (the wrong shape: a ValueError, do_POST's 400)
            ka = model_api.parse_keep_alive(req.get("keep_alive"))
            name = model_api.public_name(Path(svc.config_path)) + ":latest" if svc.config_path else svc.model
            empty = not (req.get("messages") if kind == "chat" else (req.get("prompt") or req.get("images")))
            if empty:                                          # the preload (load) and its unload (keep_alive 0)
                if ka == 0:
                    self._leases.close()  # release our admission before asking for exclusive unload
                    if svc.unload() == "busy":
                        self._json(409, {"error": "a request is running or waiting; unload when idle"})
                        return
                    reason = "unload"
                else:
                    svc.keep_alive_s = ka
                    svc.fifo.acquire(blocking=True)
                    try:
                        svc.ensure_engine()
                    except Exception as e:  # noqa: BLE001 - the reason goes back to the caller
                        self._json(503, {"error": f"the engine did not start: {e}"})
                        return
                    finally:
                        svc.fifo.release()
                    reason = "load"
                o = {"model": name, "created_at": model_api._iso(time.time()), "done": True, "done_reason": reason}
                o.update({"message": {"role": "assistant", "content": ""}} if kind == "chat" else {"response": ""})
                self._json(200, o)
                return
            oreq = model_api.chat_to_openai(req) if kind == "chat" else model_api.generate_to_openai(req)
            svc.keep_alive_s = ka                               # (the model stays loaded that long after this request)
            oreq = svc.with_shared(oreq, "openai")
            oreq["_monitor_admission"] = getattr(self, "_monitor_admission", None)
            oreq["_api"] = "openai"
            oreq["_usage"] = self._usage_who()                  # (Token usage: the client's name, never its key)
            svc.check_request(oreq)
            messages, tools, kw = openai_to_messages(oreq, deepseek=getattr(svc.template, "deepseek", False), glm_dsa=getattr(svc.template, "glm_dsa", False), inkling=getattr(svc.template, "inkling", False),
                                                     qwen4=getattr(svc.template, "qwen4", False),
                                                     nemochonk=getattr(svc.template, "nemochonk", False))
            max_new = int(oreq.get("max_tokens") or 0)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, guard=svc._loop_guard_on(oreq))
            if kw.get("_prefill"):
                oreq = {**oreq, "_prefill": kw["_prefill"], "_starts": kw.get("_starts")}
            oreq = {**oreq, "_blocked": kw.get("_blocked"), "_think_resume": kw.get("_think_resume"),
                    "_think_max": kw.get("_think_max"),         # (GLM-5.3: Max's long budget, Service.asked_max)
                    "_think_after": kw.get("_think_after")}      # (Inkling 2: what may follow a closed thinking)
            cancel = threading.Event()
            watch_client(self, cancel)
            chunks = openai_chunks(svc, oreq, ids, thinking, tools, max_new, cancel)
            tr = model_api.Translator(name, kind)

            def line(ev):
                self.wfile.write((json.dumps(ev, ensure_ascii=False) + "\n").encode())
            try:
                if not oreq.get("stream"):
                    pieces = [ev for c in with_partial(chunks, openai_texts) for ev in tr.feed(c)]
                    calls = [c for ev in tr.finish_calls() for c in ev["message"]["tool_calls"]]
                    last = tr.done()
                    if kind == "chat":
                        msg = {"role": "assistant", "content": "".join(p["message"]["content"] for p in pieces)}
                        think = "".join(p["message"].get("thinking", "") for p in pieces)
                        if think:
                            msg["thinking"] = think
                        if calls:
                            msg["tool_calls"] = calls
                        last["message"] = msg
                    else:
                        last["response"] = "".join(p["response"] for p in pieces)
                    self._json(200, last)
                else:
                    self._ndjson_start()
                    for c in chunks:
                        for ev in tr.feed(c):
                            line(ev)
                            self.wfile.flush()
                    for ev in tr.finish_calls() + [tr.done()]:
                        line(ev)
                    self.wfile.flush()
            except OSError:
                cancel.set()
                chunks.close()
            except EngineFault as e:                             # (#827: not streamed - a 422 with what it wrote)
                if self.answer_started:
                    line({"error": died_text(e)})
                else:
                    self._json(ENGINE_ERROR_STATUS, {"error": died_text(e), "error_type": "engine_error",
                                                     "partial_text": e.partial_text,
                                                     **({"partial_thinking": e.partial_reasoning}
                                                        if e.partial_reasoning else {})})
            except EngineDied as e:
                if self.answer_started:
                    line({"error": died_text(e)})
                else:
                    self._json(503, {"error": died_text(e)})
            finally:
                if ka == 0:                                      # keep_alive 0: out of memory as soon as it is idle
                    threading.Thread(target=svc.unload, daemon=True).start()

        def _model_catalog(self):
            engine, vision, alias, active, unloaded = (
                svc.engine, svc.vision, svc.model, svc.config_path, svc.unloaded)
            alive = not hasattr(engine, 'alive') or engine.alive()
            live = {'id': alias, 'object': 'model',
                    'status': {'value': 'loaded' if alive else 'unloaded'},
                    'context_length': engine.max_context, 'meta': {'n_ctx': engine.max_context},
                    'architecture': {'input_modalities': ['text'] if vision is None else
                                     ['text', 'image', 'video'] if isinstance(vision, Vision) else
                                     ['text', 'image'], 'output_modalities': ['text']}}
            if not (svc.residency and getattr(svc, "model_management", False) and active):
                return [live] if alive or unloaded else []
            g = svc.residency
            with g.cv:
                loading = g.target if g.state == 'loading' else None
            rows = []
            for path in models.config_paths(svc.models_root()):
                ident = model_api.public_name(path)
                if path.resolve() == Path(active).resolve():
                    row = {**live, 'id': ident}
                else:
                    cfg = models.read(path)
                    if models.missing(cfg):
                        continue
                    settings = models.settings_of(cfg)
                    ctx = settings.get('context')
                    row = {'id': ident, 'object': 'model', 'status': {'value': 'unloaded'},
                           'architecture': {'input_modalities': ['text', 'image'] if settings.get('images')
                                            else ['text'], 'output_modalities': ['text']}}
                    if isinstance(ctx, int) and ctx > 0:
                        row.update(context_length=ctx, meta={'n_ctx': ctx})
                if path.name == loading:
                    row['status'] = {'value': 'loading'}
                rows.append(row)
            if not any(row['id'] == alias for row in rows):
                if Path(active).name == loading:
                    live['status'] = {'value': 'loading'}
                rows.insert(0, live)
            return rows

        def _models_sse(self):
            """llama.cpp's /models/sse: the Models page's live state, a snapshot every few seconds."""
            if not getattr(svc, "model_management", False):
                self._json(404, {"error": {"message": "model management is off (remove \"model_management\": false, or "
                                                      "MAYA_MODEL_MANAGEMENT=1, turns it on)"}})
                return
            if not self._authorized():
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while True:
                    if svc.residency:
                        rows = self._model_catalog()
                    else:
                        alive = not hasattr(svc.engine, "alive") or svc.engine.alive()
                        value = "loaded" if alive else ("unloaded" if svc.unloaded else "loading")
                        rows = [{"id": svc.model, "status": {"value": value}}]
                    payload = {"object": "list", "data": rows}
                    self.wfile.write(("data: " + json.dumps(payload) + "\n\n").encode())
                    self.wfile.flush()
                    time.sleep(5)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _cors_allow(self):
            """The Access-Control-Allow-Origin value for this request, or None: only /v1/* paths and only an origin the
            config's cors_origins lists (or "*")."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return None
            if "*" in svc.cors_origins:
                return "*"
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return origin if origin and origin in svc.cors_origins else None

        def end_headers(self):
            if self.path.split('?')[0].startswith('/metrics/requests/'):
                self.send_header('Cache-Control', 'private, no-store')
            # every answer (JSON, a stream, an error) to an allowed page carries the CORS header - one place for all
            allow = self._cors_allow()
            if allow:
                self.send_header("Access-Control-Allow-Origin", allow)
                if allow != "*":
                    self.send_header("Vary", "Origin")
            super().end_headers()

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; granted only for cors_origins
            allow = self._cors_allow()
            self.send_response(204 if allow else 403)
            if allow:
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                asked = self.headers.get("Access-Control-Request-Headers")
                self.send_header("Access-Control-Allow-Headers", asked or "Content-Type, Authorization, x-api-key")
                self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _authorized(self) -> bool:
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if given and any(hmac.compare_digest(given.encode(), k.encode()) for k in key_list(svc.api_key)):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def _usage_who(self) -> str:
            """Token usage's name for this API client: the User-Agent's product token (serve/savings.py), with the
            key's number when the config has more than one key ("key 2": never the key itself)."""
            name = savings.client_name(self.headers.get("User-Agent"))
            keys = key_list(svc.api_key) if svc.api_key else []
            if len(keys) > 1:
                auth = self.headers.get("Authorization", "")
                given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
                for i, k in enumerate(keys):
                    if given and hmac.compare_digest(given.encode(), k.encode()):
                        return f"{name} (key {i + 1})"
            return name

        def _response_owner(self):
            if not svc.api_key:
                return "public"
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            return hashlib.sha256(given.encode()).hexdigest()

        def _response_lookup(self, owner, response_id):
            try:
                return svc.response_jobs.get(owner, response_id)
            except KeyError:
                return svc.responses.get(owner, response_id)

        def _background_stream(self, owner, response_id, after=-1):
            try:
                svc.response_jobs.check_cursor(owner, response_id, after)
            except KeyError:
                raise JobError(409, "background event history is no longer retained") from None
            with svc.response_jobs.reader(owner, response_id, after) as events:
                self._write_background_stream(events, after)

        def _write_background_stream(self, events, after):
            self.connection.settimeout(svc.response_limits["STREAM_TIMEOUT_S"])
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, payload = item
                        after = payload["sequence_number"]
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(payload, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except (JobError, KeyError) as exc:
                payload = {"type": "error", "code": "event_history_unavailable", "param": None,
                           "message": str(exc), "sequence_number": after + 1}
                try:
                    self.wfile.write(b"event: error\ndata: " + json.dumps(payload).encode() + b"\n\n")
                except OSError:
                    pass
            except OSError:
                pass
            finally:
                events.close()

        def _response_resource(self, delete=False):
            if not self._authorized():
                return
            parts = self.path.split("?")[0].rstrip("/").removeprefix("/v1/responses/").split("/")
            query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
            if len(parts) > 2 or (len(parts) == 2 and (parts[1] != "input_items" or delete)):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                owner = self._response_owner()
                if delete:
                    if query:
                        raise ValueError("response deletion does not support query options")
                    removed = False
                    for store in (svc.response_jobs, svc.responses):
                        try:
                            store.delete(owner, parts[0])
                            removed = True
                        except KeyError:
                            pass
                    if not removed:
                        raise KeyError(parts[0])
                    return self._json(200, {"id": parts[0], "object": "response.deleted", "deleted": True})
                stored = self._response_lookup(owner, parts[0])
                if len(parts) == 1 and query:
                    if (set(query) - {"stream", "starting_after"} or query.get("stream") != ["true"] or
                            any(len(value) != 1 for value in query.values())):
                        raise ValueError("retrieve accepts stream=true and optional starting_after")
                    after = int(query["starting_after"][0]) if "starting_after" in query else -1
                    if "starting_after" in query and after < 0:
                        raise ValueError("starting_after must be nonnegative")
                    return self._background_stream(owner, parts[0], after)
                result = input_page(stored["input"], query) if len(parts) == 2 else stored["response"]
                self._json(200, result)
            except KeyError:
                self._json(404, {"error": {"type": "invalid_request_error", "message": "stored response not found"}})
            except (JobError, StoreBusy) as exc:
                self._json(getattr(exc, "status", 503), {"error": {"type": "server_error", "message": str(exc)}})
            except ValueError as exc:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(exc)}})

        def _response_cancel(self, path):
            parts = path.removeprefix("/v1/responses/").split("/")
            if len(parts) != 2 or parts[1] != "cancel" or "?" in self.path:
                return self._json(404, {"error": {"message": "not found"}})
            owner = self._response_owner()
            try:
                out = svc.response_jobs.cancel(owner, parts[0])
            except KeyError:
                try:
                    out = self._response_lookup(owner, parts[0])["response"]
                except KeyError:
                    return self._json(404, {"error": {"message": "background response not found"}})
                if not out.get("background"):
                    raise ValueError("only background responses can be cancelled")
            self._json(200, out)

        def do_DELETE(self):
            if self._foreign_page():
                return
            if self.path.split("?")[0].startswith("/v1/responses/"):
                self._response_resource(delete=True)
            elif self.path.split("?")[0].rstrip("/") == "/api/delete":
                if self._authorized():
                    self._mapi_post("/api/delete")
            elif self._authorized():
                self._json(404, {"error": {"message": "not found"}})

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if not getattr(svc, "web_ui", True) and (path in ("", "/web") or path.startswith(("/web/", "/fonts/"))):
                # "web_ui": false (an API-only server, #1089): no page and none of its files, as any unknown path; the
                # API, /health and the page's data routes (each behind the API key when one is set) as before
                self._json(404, {"error": {"message": "not found"}})
                return
            if path == "/models/sse":
                self._models_sse()
                return
            if path in ("/api/tags", "/api/ps", "/api/version", "/api/catalog", "/api/pull/status"):
                if self._authorized():
                    self._mapi_get(path)
                return
            if path.startswith("/v1/responses/"):
                self._response_resource()
                return
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL: serve/web/fonts); the page falls back to the system font
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/web":
                # a home-screen icon saved with the manifest's old start_url (/web/): the page is one level up. Relative,
                # so it still works behind a path-prefixed proxy
                raw = self.path.split("?")[0]
                query = self.path[len(raw):]
                self.send_response(302)
                self.send_header("Location", ("../" if raw.endswith("/") else "./") + query)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml", ".png": "image/png", ".webmanifest": "application/manifest+json"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics":
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path.startswith('/metrics/requests/'):
                if self._authorized():
                    self._json(*svc.request_prompt(path[len('/metrics/requests/'):]))
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web app's switch and Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "":
                body = (ROOT / "serve" / "web" / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/health":
                # the run config's recommended settings: the web app's Chat defaults until its user picks their own
                rec = {k: v for k, v in svc.sampling_defaults.items() if k in ("temperature", "top_p", "top_k", "min_p")}
                if svc.default_effort:   # (MiniMax's and Inkling's by their own names, CYBER-FROST's by Qwen's three)
                    named = getattr(svc.template, "minimax", False) or getattr(svc.template, "inkling", False)
                    rec["reasoning_effort"] = (effort_name if named else effort_level)(
                        svc.default_effort) or svc.default_effort
                    if getattr(svc.template, "forced_thinking", False):
                        rec["reasoning_effort"] = QWEN_EFFORT.get(rec["reasoning_effort"], rec["reasoning_effort"])
                    if getattr(svc.template, "hy4", False) or getattr(svc.template, "ling", False) or \
                            getattr(svc.template, "qwen4", False) or getattr(svc.template, "nemochonk", False):
                        rec["reasoning_effort"] = svc.template.effort_shown(svc.default_effort) or \
                            rec["reasoning_effort"]
                # Hy4-flash alone: its two levels (the page offers these and no others)
                levels = svc.template.thinking_levels()
                self._json(200, {"status": "updating" if svc.updater.busy() else
                                           "reloading" if svc.reloading() else "ok",
                                 "max_context": svc.engine.max_context, "model": svc.model,
                                 "max_text_file": text_file_limit(svc.engine.max_context),
                                 "model_label": svc.model_label,   # (the model first: "GLM-5.3-Flash · Maya-S24")
                                 "images": svc.vision is not None, "api_key": bool(svc.api_key), "defaults": rec,
                                 # videos: the llama.cpp encoder's (as /v1/models' input_modalities); DeepSeek's and
                                 # MiniMax's engine-run towers read pictures only
                                 "videos": isinstance(svc.vision, Vision),
                                 "version": MAYA_VERSION, "mcp_tools": bool(svc.mcp), "unloaded": svc.unloaded,
                                 # the web chat sends past answers' thinking back (a Qwen3.x template keeps it): the
                                 # history then reads as the model wrote it, and the next turn goes on from there
                                 "history_thinking": bool(getattr(svc.template, "keeps_thinking", False)),
                                 # refusal ablation: the Chat's switch shows only with a direction loaded; its
                                 # starting position the model's default (the Models page's)
                                 "ablate": svc.ablate_state(),
                                 # GLM-5.3 (glm-dsa) alone: no vision tower at all - the page's attachments say so
                                 # (not "images are off": no setting turns them on)
                                 **({"text_only": True} if svc.text_only() else {}),
                                 **({"thinking_levels": levels} if levels else {}),
                                 # GLM-5.3 alone, while its budget is the default: the most a Max its user picks may
                                 # think (the page then marks a level left at the default: strata_level_default)
                                 **({"thinking_budget_max": svc.think_budget_max}
                                    if getattr(svc, "think_budget_max", 0) else {})})
            elif path == "/api/context":
                # the dashboard's Context size: the range, the measured cost of the current size, a reload's state
                if self._authorized():
                    self._json(200, svc.context_limits())
            elif path == "/api/thinking-budget":
                if self._authorized():
                    self._json(200, svc.think_budget_info())
            elif path == "/api/port":
                # the dashboard's Port: where the server listens, and whether a new one applies at once
                if self._authorized():
                    self._json(200, svc.port_info())
            elif path == "/api/turbo":
                # the Turbo button (Settings > Chat defaults): on or off, and what it would change in the engine
                if self._authorized():
                    self._json(200, svc.turbo_info())
            elif path == "/api/models":
                # the Models page: the configs the setup wrote, the running one, each one's engine settings
                if self._authorized():
                    self._json(200, svc.models_info())
            elif path == "/api/savings":
                # the sidebar's Saved: what the model's own API would have charged for the same tokens, per model
                if self._authorized():
                    self._json(200, svc.savings.report() if svc.savings is not None else {"usd": None, "models": []})
            elif path == "/api/usage":
                # Settings > Token usage: ?period=today|7|30|all
                if self._authorized():
                    if svc.savings is None:
                        self._json(200, {"period": None, "totals": None, "rows": [], "chart": {"unit": "day", "bars": []}})
                    else:
                        q = parse_qs(urlsplit(self.path).query)
                        self._json(200, svc.savings.usage(q.get("period", ["today"])[0]))
            elif path == "/api/update":
                # About > Updates: the latest release (GitHub, cached six hours; ?force=1 asks now) and whether this
                # folder can update itself
                if self._authorized():
                    self._json(200, svc.updater.check(force="force=1" in self.path))
            elif path == "/api/report":
                # the dashboard's Copy report: what an issue needs (the run config's secrets left out)
                if self._authorized():
                    body = svc.report().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
            elif path == "/status":
                if not self._authorized():   # (it carries `tail`: the last 600 characters written)
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                    writing = len(svc.current_requests)       # any answer being written (--parallel: several)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if writing:
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                s.pop("started", None)
                self._json(200, s)
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    self._json(200, {'object': 'list', 'data': self._model_catalog()})
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                    n_slots = max(1, int(getattr(svc.engine, "multi", 0) or 0))
                    with svc.status_lock:
                        active = svc.active
                    slots = [{"id": i, "n_ctx": svc.engine.max_context,
                              "is_processing": busy if n_slots == 1 else i < active} for i in range(n_slots)]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            elif path == "/v1/strata/stream":
                if self._authorized():
                    self._job_get()
            else:
                self._json(404, {"error": {"message": "not found"}})

        def _foreign_page(self) -> bool:
            """A browser page on another site (its Origin neither this server nor in cors_origins): it can post a
            text/plain body with no CORS preflight (CSRF), so it is refused before anything runs.  curl and the SDKs
            send no Origin."""
            origin = self.headers.get("Origin")
            if not origin or origin.split("://", 1)[-1] == self.headers.get("Host", "") or self._cors_allow():
                return False
            self._json(403, {"error": {"type": "permission_error", "message": "requests from other web pages are "
                                       "refused (the config's cors_origins lists the pages allowed)"}})
            return True

        def _fail(self, code, kind, message):
            """An error as JSON, while nothing was sent; once an answer has begun (a stream), only the log has it."""
            if self.answer_started:
                print(f"[maya] request failed mid-answer: {message}", file=sys.stderr, flush=True)
                self.close_connection = True
                return
            self._json(code, {"error": {"type": kind, "message": message}})

        def do_POST(self):
            with contextlib.ExitStack() as self._leases:
                try:
                    self._post()
                except Unavailable as e:
                    if str(e) != 'disconnected':
                        self._json(503, {'error': {'type': 'overloaded_error', 'message': str(e)}})

        def _post(self):
            TURN.clear() if TURN_TRACE else None
            turn_mark("http")
            if not self._authorized() or self._foreign_page():
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            try:
                if path in ("/models/load", "/models/unload"):
                    self._llamacpp_model(path.rsplit("/", 1)[1])
                    return
                if path.startswith("/v1/responses/") and path.endswith("/cancel"):
                    self._response_cancel(path)
                    return
                if path in ("/api/show", "/api/pull", "/api/pull/cancel", "/api/delete", "/api/chat", "/api/generate"):
                    self._mapi_post(path)
                    return
                if path == "/settings":
                    self._settings()
                    return
                if path in ("/attach", "/pdf"):
                    self._attach()
                    return
                if path == "/v1/strata/cancel":
                    self._job_cancel()
                    return
                if path == "/api/context":
                    self._context()
                    return
                if path == "/api/port":
                    self._port()
                    return
                if path == "/api/thinking-budget":
                    body = self._body()
                    if not self._own_page("the thinking budget can be changed"):
                        return
                    try:
                        req = json.loads(body or b"{}")
                        out = svc.set_think_budget(req.get("budget") if isinstance(req, dict) else None)
                    except (TypeError, ValueError, OSError) as e:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                        return
                    self._json(200, out)
                    return
                if path == "/api/update":
                    self._update()
                    return
                if path == "/api/turbo":
                    self._turbo()
                    return
                if path in ("/api/models/settings", "/api/models/switch", "/api/models/delete", "/api/models/leftovers"):
                    self._models(path.rsplit("/", 1)[1])
                    return
                if path == "/api/savings/reset":
                    # it clears every model's count: the app's own page only
                    self._body()
                    if not self._own_page("the savings can be reset"):
                        return
                    if svc.savings is None:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": "nothing is counted here"}})
                        return
                    svc.savings.reset()
                    self._json(200, svc.savings.report())
                    return
                if path == "/api/usage/reset":
                    # Token usage's "Start over from 0": the app's own page only
                    self._body()
                    if not self._own_page("the token usage can be reset"):
                        return
                    if svc.savings is None:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": "nothing is counted here"}})
                        return
                    svc.savings.usage_reset()
                    q = parse_qs(urlsplit(self.path).query)
                    self._json(200, svc.savings.usage(q.get("period", ["today"])[0]))
                    return
                if path == "/api/savings/prices":
                    # Settings > Savings: a model's API prices ({"model", "price": {input, cached, output} or null:
                    # the built-in ones}); every total is counted again with them - the app's own page only
                    body = self._body()
                    if not self._own_page("the prices can be changed"):
                        return
                    try:
                        req = json.loads(body or b"{}")
                        if svc.savings is None:
                            raise ValueError("nothing is counted here")
                        if not isinstance(req, dict):
                            raise ValueError("the request body must be a JSON object")
                        svc.savings.set_price(req.get("model"), req.get("price"))
                    except (TypeError, ValueError) as e:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                        return
                    self._json(200, svc.savings.report())
                    return
                raw_ = self._body()
                turn_mark("body")
                req = json.loads(raw_ or b"{}")
                turn_mark("json")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
                if path == "/api/tokens":                    # the context meter: a prompt's size, nothing run
                    self._json(200, svc.count_tokens(req))
                    return
                if path == "/tokenize":                      # llama.cpp's and vLLM's: a text's or a prompt's ids
                    self._json(200, svc.tokenize(req))
                    return
                if path == "/detokenize":
                    self._json(200, svc.detokenize(req))
                    return
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages") and (svc.reloading() or svc.updater.busy()):
                    # a context change is reloading the model, or Maya is updating: say so, and when to try again
                    why = ("Project Maya is updating and starts again in a few minutes" if svc.updater.busy() else
                           "the model is reloading with a new context size; try again in a minute")
                    body = json.dumps({"error": {"type": "overloaded_error", "message": why}}).encode()
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "30")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
                    display_api = ("anthropic" if path == "/v1/messages" else
                                   "web" if path == "/v1/chat/completions" and req.get("strata_resume") is True else "openai")
                    if not self._mapi_target(req.get("model"), strict=False, display_api=display_api):
                        return
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
                    # (a list of messages of the wrong shape, or no message at all: a 400 in plain words before
                    # anything reads it.  Only Chat Completions and Anthropic's messages need a message to answer
                    # with; /v1/responses checks its own `input` (serve/responses.py, whose message stays as is))
                    check_messages(req, "input" if path == "/v1/responses" else "messages",
                                   nonempty=path != "/v1/responses")
                    # file parts (OpenAI file / Responses input_file / Anthropic document): their text, or a
                    # scanned PDF's pages as pictures, before anything reads the messages (serve/attach.py)
                    attach.expand_request(req, {"/v1/responses": "responses", "/v1/messages": "anthropic"}.get(
                        path, "openai"), want_images=svc.vision is not None,
                        text_limit=text_file_limit(svc.engine.max_context),
                        **({"text_only": svc.text_only()} if svc.text_only() else {}))   # (GLM-5.3's words)
                if path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/responses":
                    self._responses(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except BadBody as e:
                self._fail(e.status, "invalid_request_error", str(e))
            except (JobError, StoreBusy) as e:
                self._fail(getattr(e, "status", 503), "server_error", str(e))
            except ValueError as e:                          # (a ContextOverflow with its code: #432)
                if self.answer_started:
                    self._fail(400, "invalid_request_error", str(e))
                else:
                    self._json(400, error_body(e))
            except EngineFault as e:                         # (#827: not streamed - a status SDKs do not retry)
                if self.answer_started:
                    self._fail(503, "server_error", died_text(e))
                else:
                    self._json(ENGINE_ERROR_STATUS, engine_error_body(e, anthropic=path == "/v1/messages"))
            except EngineDied as e:
                self._fail(503, "server_error", died_text(e))
            except (RuntimeError, OSError) as e:
                # (an engine restart that failed raises one of these off ensure_engine - the engine's own #351
                #  promised the next request "starts it again or says why it cannot": this is the says-why half.
                #  /models/load and /api/chat already caught it; without the clause the connection closed with no
                #  answer, and an SDK cannot tell a restart failure from a crashed server)
                traceback.print_exc()
                self._fail(503, "server_error", f"the engine could not be started ({e})")
            except TemplateError as e:
                # the chat template refusing the request it was handed (a message with an unknown role, or no role:
                # serve/chat_template.jinja's raise_exception).  jinja2's exception is no ValueError, so it escaped
                # every clause above and socketserver closed the socket with no answer at all - and a client that gets
                # nothing cannot tell a bad request from a route the server does not serve
                traceback.print_exc()
                self._fail(400, "invalid_request_error", f"malformed request ({e})")
            except (KeyError, TypeError, AttributeError, IndexError) as e:
                # a field of the wrong shape (Strata: a 400 with the traceback in the log, not a dropped connection)
                traceback.print_exc()
                self._fail(400, "invalid_request_error", f"malformed request ({type(e).__name__}: {e})")

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model != svc.model:
                self._json(404, {"error": {"message": "model not found"}})
                return
            if hasattr(svc.engine, "alive") and not svc.engine.alive() and not svc.unloaded:
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            defaults = {**svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "multi", 0) or 0)), "model_alias": svc.model, "chat_template": svc.template.source,
                     "modalities": {"vision": svc.vision is not None}, "models_autoload": False,
                     "is_sleeping": False}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "Strata " + str(version)
            # Maya's refusal ablation: whether the engine has a direction loaded (the Chat's switch shows only then),
            # and the model's default for requests that leave `ablate` out (the Models page's)
            props["ablate"] = svc.ablate_state()
            self._json(200, props)

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server grants only to the config's cors_origins and only on /v1/*) and no foreign Origin: a web page
            elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            origin = self.headers.get("Origin")
            if origin and origin.split("://", 1)[-1] != self.headers.get("Host", ""):
                self._json(403, {"error": {"message": f"{what} only from Maya's own page"}})
                return False
            return True

        def _context(self):
            # It reloads the model for every client, so only the app's own page may ask for it
            body = self._body()
            if not self._own_page("the context size can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                n = int(req.get("max_context")) if isinstance(req, dict) else 0
                reload = svc.set_context(n)
            except (TypeError, ValueError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, {"reload": reload})

        def _port(self):
            # It moves the server for every client, so only the app's own page may ask for it
            body = self._body()
            if not self._own_page("the port can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                n = int(req.get("port")) if isinstance(req, dict) else 0
                out = svc.set_port(n)
            except (TypeError, ValueError, OSError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, out)

        def _models(self, what: str):
            # They change which model runs, or how, for every client: only the app's own page
            body = self._body()
            if not self._own_page("models can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
                if what == "switch":
                    out = svc.switch_model(req.get("file"))
                elif what == "delete":
                    out = svc.delete_model(req.get("file"), bool(req.get("files")), bool(req.get("dry_run")),
                                           req.get("then"))
                elif what == "leftovers":
                    out = svc.delete_leftover(req.get("path"))
                else:
                    out = svc.model_settings(req.get("file"), req.get("settings") or {}, bool(req.get("dry_run")))
            except (TypeError, ValueError, OSError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(200 if what in ("delete", "leftovers") and not out.get("deleting")
                       or (what == "settings" and req.get("dry_run")) else 202, out)

        def _turbo(self):
            # It changes the engine's settings (and restarts it) for every client: only the app's own page
            body = self._body()
            if not self._own_page("Turbo can be switched"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or not isinstance(req.get("on"), bool):
                    raise ValueError('send {"on": true} or {"on": false}')
                out = svc.set_turbo(req["on"])
            except (TypeError, ValueError, OSError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202 if out.get("restarting_now") else 200, out)

        def _update(self):
            # It replaces the server's files and restarts it for every client: only the app's own page
            body = self._body()
            if not self._own_page("an update can be started"):
                return
            try:
                req = json.loads(body or b"{}")
                state = svc.updater.start(svc, expected=req)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, {"update": state})

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                shared = svc.set_shared(req.get("defaults") if isinstance(req, dict) else None)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[maya] other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[maya] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _attach(self):
            """POST /attach (and /pdf, its first name): a file the chat page attached that the browser cannot read
            itself, as its raw bytes, its name in X-File-Name (percent-encoded) - back as text (PDF, Word, Excel,
            PowerPoint, OpenDocument, EPUB, RTF, text in any common encoding), as a scanned PDF's pages in pictures
            when the model reads pictures, or as the error the page shows (serve/attach.py, #837).  The app's own
            page only, like the other dashboard routes: the API key answers it as everywhere, and where _own_page
            asks for application/json this asks for application/octet-stream (or application/pdf) - a form can
            carry neither, which is what the check is for."""
            raw = self._body()      # (read first even when refused: an unread body resets the answer on Windows)
            ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if ctype not in ("application/octet-stream", "application/pdf"):
                self._json(415, {"error": {"message": "send the file's bytes as application/octet-stream"}})
                return
            origin = self.headers.get("Origin")
            if origin and origin.split("://", 1)[-1] != self.headers.get("Host", ""):
                self._json(403, {"error": {"message": "files are read only for Maya's own page"}})
                return
            if len(raw) > attach.MAX_BYTES:
                self._json(413, {"error": {"message": f"the file is over the {attach.MAX_BYTES >> 20} MB a chat "
                                                      "attachment can be"}})
                return
            name = unquote(self.headers.get("X-File-Name", "") or "")[:255] or ("file.pdf" if ctype ==
                                                                                 "application/pdf" else "file")
            # the same text-file cap health advertises (the page's own limit), and the same images flag: a model
            # without vision gets a clear error instead of pictures its request would drop
            self._json(200, attach.extract(name, raw, want_images=svc.vision is not None,
                                           text_limit=text_file_limit(svc.engine.max_context),
                                           **({"text_only": svc.text_only()} if svc.text_only() else {})))

        def _sse(self):
            # token frames are small and flushed as they come; Nagle would otherwise hold one
            # for the peer's delayed ACK (~40 ms) on its way to the client.
            try:
                import socket
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

        def _responses(self, req):
            owner = self._response_owner()
            try:
                previous = req.get("previous_response_id")
                if previous is not None:
                    if not isinstance(previous, str) or not previous:
                        raise ValueError("previous_response_id must be a nonempty string")
                    stored = self._response_lookup(owner, previous)
                    if stored["response"]["status"] not in ("completed", "incomplete"):
                        raise JobError(409, "previous response is not a completed or incomplete generation")
                    added = req.get("input", [])
                    if isinstance(added, str):
                        added = [{"role": "user", "content": added}]
                    if not isinstance(added, list):
                        raise ValueError("input must be a string or array of input items")
                    req = {**req, "input": stored["input"] + stored["response"]["output"] + added}
            except KeyError:
                return self._json(404, {"error": {"type": "invalid_request_error",
                                                 "message": "previous_response_id: stored response not found"}})
            sampling = normalize_request(req)
            validation = sampling.pop("_response_validation")
            history = input_items(req["input"]) if req.get("store") else None
            sampling = svc.with_shared(sampling, "openai")
            sampling["_monitor_admission"] = getattr(self, "_monitor_admission", None)
            sampling["_api"] = "openai"
            sampling["_usage"] = self._usage_who()
            sampling["_responses"] = True
            svc.check_request(sampling)
            if req.get("background"):
                initial = new_response(svc.model, req, status="queued")
                work = lambda cancel, rid: self._response_work(req, sampling, history, validation, owner, cancel, rid, False)
                svc.response_jobs.store = svc.responses
                # Once queued, the job (not the HTTP reader) owns model admission.
                lease = self._leases.pop_all()
                try:
                    out = svc.response_jobs.submit(owner, initial, history, work, release=lease.close)
                except BaseException:
                    lease.close()
                    raise
                if req.get("stream"):
                    return self._background_stream(owner, out["id"])
                return self._json(200, out)
            cancel = threading.Event()
            watch_client(self, cancel)
            events = self._response_work(req, sampling, history, validation, owner, cancel)
            try:
                if not req.get("stream"):
                    out = response_collect(events)
                    if out["status"] == "failed" and "partial_text" in (out.get("error") or {}):
                        # (#827: the engine stopped it on an error - a status SDKs do not send again by themselves)
                        out["error"]["code"] = "engine_error"
                        return self._json(ENGINE_ERROR_STATUS, out)
                    return self._json(500 if out["status"] == "failed" else 200, out)
                first = next(events)
                self._sse()
                for item in itertools.chain([first], events):
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, data = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(data, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                cancel.set()
                if not self.answer_started:
                    self._json(500, {"error": {"type": "server_error", "message": "could not prepare the response"}})
            finally:
                events.close()

        def _response_work(self, req, sampling, history, validation, owner, cancel, response_id=None, persist=True):
            sampling = dict(sampling)
            # Shared thinking defaults must be resolved by the same normalizer as request values.
            messages, tools, kw = openai_to_messages(sampling, glm_dsa=getattr(svc.template, "glm_dsa", False), inkling=getattr(svc.template, "inkling", False),
                                                     qwen4=getattr(svc.template, "qwen4", False),
                                                     nemochonk=getattr(svc.template, "nemochonk", False))
            max_new = int(sampling.get("max_completion_tokens") or sampling.get("max_tokens") or 0)
            events = None
            svc.embeddings.path = None
            try:
                if cancel.is_set():
                    raise ValueError("generation was cancelled before preparation")
                ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, cancel=cancel,
                                                     guard=svc._loop_guard_on(sampling))
                if kw.get("_prefill"):
                    sampling["_prefill"] = kw["_prefill"]
                    sampling["_starts"] = kw.get("_starts")
                sampling["_blocked"] = kw.get("_blocked")
                sampling["_think_resume"] = kw.get("_think_resume")
                sampling["_think_max"] = kw.get("_think_max")          # (GLM-5.3: Max's long budget, Service.asked_max)
                sampling["_think_after"] = kw.get("_think_after")      # (Inkling 2: what may follow a closed thinking)
                effective = {**svc.sampling_defaults, **svc.shared, **sampling}
                config = {**req, **{k: effective[k] for k in ("temperature", "top_p") if k in effective}}
                run = svc.run(ids, thinking, tools, max_new, sampling, cancel)
                save = (lambda out: svc.responses.put(owner, out, history)) if req.get("store") and persist else None
                events = response_events(svc.model, config, run, len(ids), persist=save, response_id=response_id,
                                         validation=validation, cancel=cancel)
                yield from events
            finally:
                if events is not None:
                    events.close()
                # A disconnect before the generator starts, or failed preparation, cannot run Service.run's cleanup.
                emb = getattr(svc.embeddings, "path", None)
                if emb:
                    Path(emb).unlink(missing_ok=True)

        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            req["_monitor_admission"] = getattr(self, "_monitor_admission", None)
            req["_api"] = "web" if req.get("strata_resume") is True else "openai"   # the Monitor's request table
            req["_usage"] = "web" if req["_api"] == "web" else self._usage_who()      # (Token usage: web vs a client)
            svc.check_request(req)                             # a bad sampling field or logit_bias: a 400, now
            messages, tools, kw = openai_to_messages(req, deepseek=getattr(svc.template, "deepseek", False), glm_dsa=getattr(svc.template, "glm_dsa", False), inkling=getattr(svc.template, "inkling", False),
                                                     qwen4=getattr(svc.template, "qwen4", False),
                                                     nemochonk=getattr(svc.template, "nemochonk", False))
            max_req = max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)   # 0/-1: the rest
            use_mcp = req.get("strata_mcp") is True and svc.mcp is not None      # the web app's opt-in (serve/mcp.py)
            own = {t.get("name") for t in tools or []}
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            turn_mark("prepare_start")
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, guard=svc._loop_guard_on(req))
            turn_mark("prepared")
            if kw.get("_prefill"):                             # a required tool call starts the answer
                req = {**req, "_prefill": kw["_prefill"], "_starts": kw.get("_starts")}
            req = {**req, "_blocked": kw.get("_blocked")}      # calls the loop guard blocks (Service.prepare)
            req = {**req, "_think_resume": kw.get("_think_resume")}
            req = {**req, "_think_max": kw.get("_think_max")}          # (GLM-5.3: Max's long budget, Service.asked_max)
            req = {**req, "_think_after": kw.get("_think_after")}      # (Inkling 2: what may follow a closed thinking)
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            cancel = threading.Event()
            if not (req.get("stream") and req.get("strata_resume") is True):   # (the web app's runs on, by design)
                watch_client(self, cancel)
            run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                               {t["name"] for t in extra}) if use_mcp else None
            chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run)
            if not req.get("stream"):
                return self._json(200, openai_collect(with_partial(chunks, openai_texts),
                                                      logprobs=logprobs_asked(req) is not None))
            if req.get("strata_resume") is True:
                # the web app: the answer runs on if the connection drops; the page reconnects to it by id
                first = next(chunks)
                lease = self._leases.pop_all()
                try:
                    job = StreamJob(first["id"], itertools.chain(
                        [first], carry_embeddings(svc.embeddings, getattr(svc.embeddings, "path", None), chunks)),
                        cancel, release=lease.close)
                except BaseException:
                    try:
                        chunks.close()
                    finally:
                        lease.close()
                    raise
                jobs_put(job)
                self._sse()
                self._stream_job(job, 0)
                return
            self._sse()
            try:
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                cancel.set()                                 # client went away: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                err = {"error": {"type": "server_error", "message": died_text(e)}}
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                err = {"error": {"type": "server_error", "message": str(e)}}   # headers are sent, so no 400 now
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")

        def _stream_job(self, job: StreamJob, n: int):
            """A StreamJob's chunks from index n as SSE until it completes; a reader that goes away leaves it running."""
            job.reader(True)
            try:
                while True:
                    items, done = job.wait(n, 10.0)
                    if not items and not done:
                        self.wfile.write(b": keep-alive\n\n")
                    for c in items:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    n += len(items)
                    self.wfile.flush()
                    if done and n >= len(job.items):
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
            except OSError:
                return
            finally:
                job.reader(False)

        def _job_get(self):
            q = parse_qs(urlsplit(self.path).query)
            job = JOBS.get(q.get("id", [""])[0])
            if job is None:
                self._json(404, {"error": {"message": "no such answer (finished more than a day ago, or the server "
                                                      "restarted since)"}})
                return
            try:
                start = max(0, int(q.get("from", ["0"])[0]))
            except ValueError:
                start = 0
            self._sse()
            self._stream_job(job, start)

        def _job_cancel(self):
            body = self._body()
            if not self._own_page("answers can be stopped"):
                return
            try:
                jid = (json.loads(body or b"{}") or {}).get("id", "")
            except ValueError:
                jid = ""
            job = JOBS.get(jid)
            if job is not None:
                job.cancel.set()
            self._json(200, {"cancelled": job is not None})

        def _anthropic(self, req):
            req = svc.with_shared(req, "anthropic")
            req["_monitor_admission"] = getattr(self, "_monitor_admission", None)
            req["_api"] = "anthropic"
            req["_usage"] = self._usage_who()
            svc.check_request(req)                             # a bad sampling field: a 400, now
            messages, tools, kw = anthropic_to_messages(req, deepseek=getattr(svc.template, "deepseek", False), glm_dsa=getattr(svc.template, "glm_dsa", False), inkling=getattr(svc.template, "inkling", False),
                                                        qwen4=getattr(svc.template, "qwen4", False),
                                                        nemochonk=getattr(svc.template, "nemochonk", False))
            max_new = int(req.get("max_tokens") or 0)                  # 0/-1: the rest of the context
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, guard=svc._loop_guard_on(req))
            if kw.get("_prefill"):                             # a required tool call starts the answer
                req = {**req, "_prefill": kw["_prefill"], "_starts": kw.get("_starts")}
            req = {**req, "_blocked": kw.get("_blocked")}      # calls the loop guard blocks (Service.prepare)
            req = {**req, "_think_resume": kw.get("_think_resume")}
            req = {**req, "_think_max": kw.get("_think_max")}          # (GLM-5.3: Max's long budget, Service.asked_max)
            req = {**req, "_think_after": kw.get("_think_after")}      # (Inkling 2: what may follow a closed thinking)
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            cancel = threading.Event()
            watch_client(self, cancel)
            events = anthropic_events(svc, req, ids, thinking, tools, max_new, cancel)
            if not req.get("stream"):
                return self._json(200, anthropic_collect(with_partial(events, anthropic_texts)))
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                err = {"type": "error", "error": {"type": "api_error", "message": died_text(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one (a forgotten second start of run-<model>.bat).  Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    # socketserver listens with a backlog of 5: an agent or a load of clients opening 30-40 connections at once got
    # "connection reset by peer" on the first ones (Strata 0.1.41); the requests wait in the server's queue instead
    # (MAYA_HTTP_BACKLOG overrides it)
    request_queue_size = _backlog()

    def server_bind(self):
        # http.server's own bind asks the resolver for the bound address's host name (socket.getfqdn) - nothing here uses
        # it, and on a PC whose resolver is slow or down every start (and every test server) waited for it, tens of seconds
        if _LISTEN_SOCK is not None:
            # systemd socket activation (maya.socket): serve on the socket maya.py handed over
            # (taken over at import - see _LISTEN_SOCK); never re-bind the port, systemd holds it
            # and queues connections until this process takes them. server_activate() re-listens
            # with our backlog; closing this socket drops our dup (systemd keeps the listener).
            self.socket = _LISTEN_SOCK
            self.server_address = self.socket.getsockname()
            self.server_name, self.server_port = self.server_address[0], self.server_address[1]
            return
        if os.environ.get("MAYA_LISTEN_FD"):
            raise SystemExit("MAYA_LISTEN_FD is set but the listening socket could not be taken over - "
                             "the handoff from maya.py is broken")
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[0], self.server_address[1]

    def server_close(self):
        service = getattr(self, "response_service", None)
        try:
            if service is not None:
                service.response_jobs.close()
                # the hardware sampler behind /metrics ends with its server's socket: each server closed with its
                # sampler left reading the sensors every second - every test server of the suite - kept a thread for
                # ever. (main()'s stop does not close the socket: the stall watchdog reads the sampler while the
                # request in progress wraps up.)
                tel = getattr(service, "telemetry", None)
                if tel is not None and callable(getattr(tel, "stop", None)):
                    tel.stop()
                    service.telemetry = None            # (a later serve() of the same service starts a new one)
        finally:
            super().server_close()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a client that hangs up needs no stack trace
            super().handle_error(request, client_address)


SERVER_ENV = ("MAYA_ENGINE_STALL_S", "MAYA_REQUEST_QUIET_S", "MAYA_DRAIN_S", "MAYA_HTTP_BACKLOG",
              "MAYA_MAX_BODY_MIB", "MAYA_FAIR_SLICE_S", "MAYA_DS4_KEEP_THINKING",
              "MAYA_SERVER_LOG", "MAYA_GLM_THINK_RESERVE", "MAYA_GLM_ROLE_STOP", "MAYA_LOOP_GUARD", "MAYA_QUEUE_PING_S",
              "MAYA_UPDATE_CHECK", "MAYA_PACK_TEMPLATE", "MAYA_GLM_ANSWER_RESERVE",
              "MAYA_REUSE_CHECK") + RESPONSE_ENV_KEYS + \
    tuple(maya_names.read_as(k) for k in ("MAYA_DS4_RESTORE_POINTS", "MAYA_DS4_RESTORE_TAIL"))


def apply_server_env(cfg: dict) -> None:
    """The config's "env" entries this server reads itself (`--env` puts every setting there; the rest go to the
    engine): in effect before it starts."""
    global ENGINE_STALL_S, REQUEST_QUIET_S, DRAIN_S
    for k in SERVER_ENV:
        v = (cfg.get("env") or {}).get(k)
        if v is not None:
            maya_names.export_env(os.environ, {k: v})      # (under both names: the server reads some by MAYA_ alone)
    ENGINE_STALL_S = _stall_seconds()
    REQUEST_QUIET_S = _quiet_seconds()
    DRAIN_S = _drain_seconds()
    Server.request_queue_size = _backlog()


def ds4_one_gpu_switch_note(cfg: dict, env: dict) -> str | None:
    """DS4_STREAM_WIN / DS4_LAND are the one-GPU decode path's switches, and that path is NVIDIA's (v1.1.27's stays on
    other cards).  Set by hand for DeepSeek on one AMD GPU they forced it on a card the path was not made for: decode 19
    -> 2 tok/s and a stalled answer (#1120).  The text to print at start for that case, else None.  Message only."""
    if models.family(cfg) != "deepseek" or cfg.get("backend") != "hip" or len(gpu_list(cfg)) > 1:
        return None
    on = [k for k in ("DS4_STREAM_WIN", "DS4_LAND") if str(env.get(k) or "").strip() not in ("", "0")]
    if not on:
        return None
    return ("[maya] NOTE: " + " and ".join(on) + (" is" if len(on) == 1 else " are") + " set, but the one-GPU decode "
            "path they belong to is NVIDIA's: it does not apply to one AMD GPU, where the default is the earlier "
            "decode path (the engine's line says so).  Forced on, they made decode much slower and stalled answers "
            "(#1120).  Remove them (and DS4_STREAM_ZC) from the environment or the config's env to run as designed.")


def warn_tight_ram(arena_mib) -> None:
    """The model's experts live in RAM (INFO arena_mib, engine 0.1.10+).  With less than ~6 GB left beside them for the
    system, the engine and this server, Linux ends the engine mid-answer when memory runs out (issue #27) and Windows
    pages to disk; say so at start instead of after a lost answer."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(f"[maya] WARNING: RAM is tight - the model's experts take {arena_mib / 1024:.1f} GB of this PC's "
              f"{total / 2**30:.0f} GB, leaving {left:.1f} GB for everything else. "
              + ("Linux may stop the engine in the middle of an answer. " if os.name != "nt" else
                 "Windows will slow down (paging to disk). ")
              + "Close other programs, or run START-HERE --setup and pick a smaller size (Q2_0 / IQ2_XS).", flush=True)


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    svc.listen = (host, httpd.server_address[1])         # (the dashboard's Port setting starts from it)
    httpd.response_service = svc
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


SHARED_KEYS = ("reasoning_effort", "temperature", "top_p", "top_k", "seed", "max_tokens", "experimental_speed_projection",
               "repetition_penalty", "frequency_penalty", "presence_penalty")


def clean_shared_defaults(d) -> dict:
    """The Chat settings other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    for key, value in d.items():
        if value is None or value == "":
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "reasoning_effort":   # (kept by its own name: medium / xhigh are MiniMax's, GLM's High / Max else)
            if effort_level(value) is None:
                raise ValueError(f"reasoning_effort: {EFFORT_WORDS}")
            value = effort_name(value)
        elif key == "temperature":
            if not number or not 0 <= value <= 2:
                raise ValueError("temperature: 0..2")
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "min_p":                            # the Chat's Min-p (the Creative preset's 0.05)
            if not number or not 0 <= value < 1:
                raise ValueError("min_p: 0 <= min_p < 1")
        elif key == "top_k":
            if not number or value != int(value) or not 0 <= value <= 64:   # (0: no top-k cut - the page's "off")
                raise ValueError("top_k: an integer 0..64")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not number or value != int(value) or value <= 0:
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key == "repetition_penalty":               # (the Chat's penalties: only those its user set)
            if not number or not 0 < value <= 10:
                raise ValueError("repetition_penalty: above 0, at most 10 (1 = off)")
        elif key in ("frequency_penalty", "presence_penalty"):
            if not number or not -2 <= value <= 2:
                raise ValueError(f"{key}: -2..2 (0 = off)")
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise ValueError("experimental_speed_projection: true or false")
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "top_p", "min_p") or key.endswith("_penalty") else value
    return out


def chat_template_path(tpath) -> Path:
    """The template a model renders with (main): its tokenizer's chat_template.jinja (the pack's copy: MiniMax's and
    DeepSeek's are tools/mm3's and tools/ds4's - DeepSeek's rendered by its pinned encoder, serve/ds41_encoding.py -
    CYBER-FROST's its own, verbatim), a GLM-5 pack's swapped for serve/glm5_chat_template.jinja (MAYA_PACK_TEMPLATE=1
    keeps the pack's), and serve/chat_template.jinja when the tokenizer has none."""
    tpl = Path(tpath) / "chat_template.jinja"
    tpl = tpl if tpl.exists() else ROOT / "serve/chat_template.jinja"
    glm5 = ROOT / "serve/glm5_chat_template.jinja"
    if glm_dsa_product.pack_is_glm_dsa(Path(tpath).parent):   # GLM-5.3 (glm-dsa): its own template, never Flash's
        return tpl if tpl.exists() and tpl.parent == Path(tpath) else glm_dsa_product.TEMPLATE
    if glm5.exists() and os.environ.get("MAYA_PACK_TEMPLATE") != "1" and tpl != glm5:
        head = tpl.read_text(encoding="utf-8", errors="replace")
        if head.startswith("[gMASK]<sop>") and "reasoning_effort in ['low', 'high']" in head:
            tpl = glm5
    return tpl


def checked_config_effort(cfg: dict, template, maya: bool) -> dict:
    """The run config with its reasoning_effort checked by the model's family (its chat template), before the model
    loads (#807): a config without one gets the model's own level (the real engine); DeepSeek's "42" becomes its level
    42 of 100 (#768).  A bad value stops the start at once (SystemExit), a number meant as tokens pointed to
    thinking_budget."""
    if "reasoning_effort" not in cfg and maya:          # (a config without one: the model's own level)
        cfg = dict(cfg, reasoning_effort=maya_quants.model_defaults(cfg)[1])
    if cfg.get("reasoning_effort") or (template.deepseek and cfg.get("reasoning_effort") is not None):
        try:
            cfg = dict(cfg, reasoning_effort=config_effort(cfg["reasoning_effort"], template.deepseek))
        except ValueError as e:
            raise SystemExit(f"[maya] config reasoning_effort: {e}")
    return cfg


def think_budget_at_max(template, cfg: dict, budget: int) -> int:
    """GLM-5.3 (glm-dsa, its template's flag): the most a request that asks for Max itself may think while `budget` is
    the run config's default (maya_quants.GLM53_MAX_THINK_BUDGET: 65536; the owner, 2026-11-07) - the server's
    Service.think_budget_max (run: as far as the request's room allows).  0 (the same budget at every level) for a
    budget the user set, for no budget, and for every other model."""
    if getattr(template, "glm_dsa", False) and budget > 0 and maya_quants.thinking_budget_is_default(cfg):
        return maya_quants.GLM53_MAX_THINK_BUDGET
    return 0


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty, frequency_penalty, penalty_last_n, seed.  The request's own fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored."""
    out = {}
    for key, value in (cfg.get("sampling") or {}).items():
        if value is None:
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "temperature":
            if not number or value < 0:
                raise SystemExit(f"[maya] config sampling.temperature={value!r}: expected a number >= 0 (0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise SystemExit(f"[maya] config sampling.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not number or not 0 <= value <= 1:
                raise SystemExit(f"[maya] config sampling.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise SystemExit(f"[maya] config sampling.top_k={value!r}: the sampled path takes an integer 1..64")
            out[key] = int(value)
        elif key == "presence_penalty":
            if not number or value < 0:
                raise SystemExit(f"[maya] config sampling.presence_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "frequency_penalty":
            if not number or value < 0:
                raise SystemExit(f"[maya] config sampling.frequency_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not number or value <= 0:
                raise SystemExit(f"[maya] config sampling.repetition_penalty={value!r}: expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not number or value != int(value) or value < -1:
                raise SystemExit(f"[maya] config sampling.penalty_last_n={value!r}: expected an integer >= -1 (0 = no "
                                 "penalties, -1 = the whole context)")
            out[key] = int(value)
        elif key == "seed":
            if not number or value != int(value) or value <= 0:
                raise SystemExit(f"[maya] config sampling.seed={value!r}: expected a positive integer")
            out[key] = int(value)
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise SystemExit(f"[maya] config sampling.experimental_speed_projection={value!r}: expected true or "
                                 "false (the default for requests that leave it out, when the engine has the vector)")
            out[key] = value
        elif key == "ablate":   # (the Models page's refusal-ablation default: requests without `ablate` take it)
            if not isinstance(value, bool):
                raise SystemExit(f"[maya] config sampling.ablate={value!r}: expected true or false (the refusal "
                                 "ablation default for requests that leave it out, when the model has a direction)")
            out[key] = value
        else:
            print(f"[maya] config sampling.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def request_stop(stop: threading.Event, why: str) -> None:
    """The server's stop, once: main() wraps up the request in progress and ends the engine."""
    if not stop.is_set():
        stop.set()
        print(f"[maya] stopping ({why}): the engine ends", flush=True)


def wait_for_stop(stop: threading.Event, step: float = 0.5) -> None:
    """main()'s wait until the server stops. It polls the flag and never waits on the Event: the signal handlers
    (stop_signals) run on this same thread, between steps, and call stop.set() - while Event.wait holds the Event's
    lock, a SIGTERM / Ctrl+C landing in it made that stop.set() wait for the same lock forever (the server never
    ended; only SIGKILL did). time.sleep is interruptible on Windows too: Ctrl+C / Ctrl+Break act within a step."""
    while not stop.is_set():
        time.sleep(step)


# The programs this server started that must not outlive it (the engine, the vision encoder).  A server that ends -
# a signal while the engine loads, an exception, sys.exit - ends them on the way out (#1181: a SIGTERM during the load
# left the engine alone, holding the GPUs and the RAM tier).
_SPAWNED: list = []
_STARTING = [True]          # until main() has the server up: a stop signal ends the engine and the server at once


_SPAWN_LOCK = threading.Lock()
_ENDING = [False]           # end_spawned has begun: a program started after it (an engine's auto-restart that was
                            # already spawning when a SIGTERM came) is ended at once instead of outliving the server


def track_spawned(proc) -> None:
    """Register a program the server started (engine.stop / close still end it the usual way)."""
    with _SPAWN_LOCK:
        late = _ENDING[0]
        if not late:
            _SPAWNED[:] = [p for p in _SPAWNED if p.poll() is None]
            _SPAWNED.append(proc)
    if late:
        with contextlib.suppress(OSError):
            proc.terminate()
        with contextlib.suppress(Exception):
            proc.wait(timeout=10)
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()


def end_spawned(grace: float = 5.0) -> None:
    """End every program this server started that still runs, with what it started in turn: asked first (SIGTERM),
    killed after `grace` seconds; on Windows the whole tree (taskkill /T) at once.  From here on a program the server
    still starts (track_spawned) is ended as it is registered."""
    with _SPAWN_LOCK:
        _ENDING[0] = True
        procs = [p for p in _SPAWNED if p.poll() is None]
    if not procs:
        return
    if os.name == "nt":
        for p in procs:
            try:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=30)
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                p.kill()
            except OSError:
                pass
    else:
        import signal
        kids = []
        for p in procs:
            try:
                import psutil
                kids += psutil.Process(p.pid).children(recursive=True)
            except Exception:  # noqa: BLE001 - no psutil: the child alone
                pass
        for p in procs:
            with contextlib.suppress(OSError):
                p.send_signal(signal.SIGTERM)
        end = time.monotonic() + grace
        for p in procs:
            with contextlib.suppress(Exception):
                p.wait(timeout=max(0.1, end - time.monotonic()))
            if p.poll() is None:
                with contextlib.suppress(OSError):
                    p.kill()
        for k in kids:
            with contextlib.suppress(Exception):
                if k.is_running():
                    k.kill()
    for p in procs:
        with contextlib.suppress(Exception):
            p.wait(timeout=10)


atexit.register(end_spawned)


def stop_signals(stop: threading.Event) -> None:
    """SIGTERM, SIGINT (Ctrl+C), SIGHUP (the terminal closed) and Windows' SIGBREAK (Ctrl+Break) stop the server
    (request_stop).  A later one is ignored while it stops - but a second Ctrl+C raises KeyboardInterrupt: at once.  A
    signal that is ignored (nohup) stays ignored.  main() installs them before it starts the engine: one that comes
    while the engine loads (nothing is serving yet, nothing to wrap up) ends the engine and the server right there."""
    import signal

    def on(signum, frame):
        if stop.is_set():
            if signum == signal.SIGINT:
                raise KeyboardInterrupt
            return
        request_stop(stop, signal.Signals(signum).name)
        if _STARTING[0]:
            end_spawned()
            raise SystemExit(128 + int(signum))
    for name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, name, None)
        try:
            if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:
                signal.signal(sig, on)
        except (OSError, RuntimeError, ValueError):
            pass


def _fileno(f) -> int | None:
    """A stream's descriptor, or None (an in-memory stream, a closed one)."""
    try:
        return f.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def watch_parent(stop, stdin=None, getppid=None, poll: float = 1.0) -> None:
    """--parent-pipe: stdin is a pipe from the program that started the server (maya.py), which writes nothing and
    holds it open while it runs.  Its end - however that program ended: a crash, SIGKILL, Task Manager - closes it,
    and the EOF stops the server (`stop(why)`) as Ctrl+C does.  On POSIX a new parent process does too (the parent
    ended and init or a subreaper took the server).  Both watch from threads of their own."""
    src = stdin if stdin is not None else getattr(sys.stdin, "buffer", None)

    def closed_polling():
        # Windows: the CRT keeps a descriptor's lock for a whole blocking read(), and the first `import numpy` (a
        # picture, in a request's thread) waits on stdin's: the server froze (#444).  Polling the pipe holds no lock.
        import ctypes
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h = wintypes.HANDLE(msvcrt.get_osfhandle(src.fileno()))
        avail = wintypes.DWORD()
        while k32.PeekNamedPipe(h, None, 0, None, ctypes.byref(avail), None):
            if avail.value:
                src.read1(avail.value)
            time.sleep(0.25)
        return ctypes.get_last_error() == 109      # ERROR_BROKEN_PIPE: the parent's end is closed

    def eof():
        try:
            if not (os.name == "nt" and stdin is None and closed_polling()):
                fd = _fileno(src) if os.name != "nt" else None
                if fd is not None:
                    # POSIX: the descriptor itself, not the buffered stdin - a thread blocked in the buffer's read()
                    # holds its lock, and a server that ends while maya.py still runs (a SIGTERM to the server itself)
                    # could not close stdin at its exit: "Fatal Python error: _enter_buffered_busy", an abort (rc 250
                    # through maya.py) instead of 0.  os.read holds no lock of Python's.
                    while os.read(fd, 1 << 12):
                        pass
                else:
                    while src.read(1 << 12):
                        pass
        except (OSError, ValueError, AttributeError):
            pass
        stop("the program that started it ended")
    if src is not None:
        threading.Thread(target=eof, name="parent-pipe", daemon=True).start()
    if os.name == "nt" and getppid is None:
        return
    getppid = getppid or os.getppid
    first = getppid()

    def orphan():
        while getppid() == first:
            time.sleep(poll)
        stop("its parent process ended")
    threading.Thread(target=orphan, name="parent-pid", daemon=True).start()


class ServerLogTee:
    """stdout as it was, and the same text appended to the run's log (where the engine already writes its own lines).
    This server only printed to the terminal, so a run whose window was closed - or that was started by a script - left
    no record of what it did: a request that waited minutes for its turn, an engine restarted mid-session, a queue that
    stopped moving.  That record is what a report of a stuck server needs."""

    def __init__(self, stream, handle):
        self.stream, self.handle = stream, handle
        self.lock = threading.Lock()

    def write(self, text):
        with self.lock:
            try:
                self.handle.write(text)
            except (OSError, ValueError):                # the log went away: the terminal still gets the line
                pass
        return self.stream.write(text)

    def flush(self):
        try:
            self.stream.flush()
        except (OSError, ValueError):
            pass
        with self.lock:
            try:
                self.handle.flush()
            except (OSError, ValueError):
                pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


class StampedStdout:
    """stdout with a local `HH:MM:SS ` before each of this server's own lines (`[maya] ...`, #783); the engine's lines and
    any other text pass through as they are.  A line is stamped when it starts, whatever pieces print() writes it in."""

    def __init__(self, stream):
        self.stream, self.at_start, self.lock = stream, True, threading.Lock()

    def write(self, text):
        with self.lock:
            out = []
            for seg in text.splitlines(keepends=True):
                if self.at_start and seg.startswith("[maya]"):
                    out.append(time.strftime("%H:%M:%S "))
                out.append(seg)
                self.at_start = seg.endswith(chr(10)) or seg.endswith(chr(13))
            if out:
                self.stream.write("".join(out))
        return len(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def tee_server_log(path: str) -> None:
    """This server's own lines (`[maya] ...`) go to `path` as well as this terminal (MAYA_SERVER_LOG=0: terminal
    only).  The engine's stderr is already appended there, so the file tells both sides of a request."""
    path = os.path.abspath(path)
    if not path or isinstance(sys.stdout, ServerLogTee):
        return
    try:
        handle = open(path, "a", encoding="utf-8", buffering=1)
    except OSError as e:
        print(f"[maya] this server's lines cannot also go to {path} ({e}): they stay on this terminal", flush=True)
        return
    print(f"[maya] this server's lines go to {path} too", flush=True)
    sys.stdout = ServerLogTee(sys.stdout, handle)


def prepare_runtime(a, cfg):
    """Resolve every non-destructive target input before a resident may be closed.

    This plan owns no engine/encoder process. Startup consumes its tokenizer,
    validated defaults, metadata, vision probe result and exact command, rather
    than re-reading/re-validating them after teardown.
    """
    tok = ByteTokenizer()
    tpath = Path(a.tokenizer)
    if a.engine == "maya" and not (tpath / "vocab.json").exists():
        raise ValueError(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
    q4tok = None
    if (tpath / "vocab.json").exists():                 # Qwen4 (tokenizer.json pre "qwen4"): serve/qwen4_tokenizer.py
        from serve.qwen4_tokenizer import load_tokenizer as load_qwen4_tokenizer
        q4tok = load_qwen4_tokenizer(tpath)
    if q4tok is not None:
        tok = q4tok
    elif (tpath / "vocab.json").exists():
        import strata_tokenizer as ST
        tok = ST.Tokenizer.from_dir(tpath)              # with the pack's own pre-tokenizer (GLM: glm4, #27)
    # the model's own chat template (exported with its tokenizer), else the original model's.  A GLM-5.3-Flash pack's
    # copy is the one its GGUF carried (August's): the template zai-org publishes now renders the same prompts and
    # matches tool results to their calls without nested loops (zai-org/GLM-5.3-Flash PR #63: 100 parallel calls
    # 137 -> 6 ms a render), so the server uses the copy shipped here (serve/glm5_chat_template.jinja) for a GLM-5
    # pack.  MAYA_PACK_TEMPLATE=1 keeps the pack's own.  Read before the load: it tells the model's family, by which
    # the config's reasoning_effort is checked here, not after the minutes of loading (#807)
    glm_dsa = glm_dsa_product.config_is_glm_dsa(cfg) or glm_dsa_product.pack_is_glm_dsa(tpath.parent)
    template = ChatTemplate(chat_template_path(tpath), glm_dsa=glm_dsa)
    if glm_dsa:
        print(f"[maya] GLM-5.3 (glm-dsa), text only; chat template: {template.dialect.describe()}", flush=True)
    cfg = checked_config_effort(cfg, template, a.engine == "maya")
    if a.engine == "maya":
        if not cfg:
            raise ValueError("--engine maya needs --config")
        # GLM on an AMD APU with an NVIDIA card beside it ("mixed_gpus": true): the card leads, the APU helps
        # (serve/glm_link.py; a config without the key starts as before)
        cfg, link_line = glm_link.at_start(cfg)
        if link_line:
            print(link_line, flush=True)
        vision = None
        env = child_env(cfg)
        if note := ds4_one_gpu_switch_note(cfg, env):
            print(note, flush=True)
        sampling_defaults = sampling_defaults_from_config(cfg)
        if "sampling" not in cfg:                       # (a config without them: the model's own, not none)
            sampling_defaults = maya_quants.model_defaults(cfg)[0]
        if models.ablate_default(cfg):                  # (refusal ablation on by default: the Models page's switch)
            sampling_defaults = {**(sampling_defaults or {}), "ablate": True}
        if sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
            print(f"[maya] sampling defaults from the {'config' if 'sampling' in cfg else 'model'}: {pretty}",
                  flush=True)
        vcfg_in = cfg.get("vision") or None
        # pictures: the encoder's environment, whether it runs on demand, and the engine's environment (one function,
        # also the bench's: tools/maya_bench.py start_command)
        vcfg, venv, on_demand, fp, engine_env = vision_plan(cfg, env, Path(a.config).resolve().with_name("vision-memory.json"))
        if on_demand:
            print(f"[maya] images: the vision encoder needs {fp[1] / 2**30:.2f} GB on this GPU at up to {fp[0]} "
                  "image tokens", flush=True)
        elif vcfg_in and vcfg_in.get("gpu") and vcfg and not vcfg.get("gpu"):
            print("[maya] images: the vision encoder could not be measured on the GPU - it runs on the CPU",
                  flush=True)
        spawn = engine_spawn_from_config(cfg, env=engine_env)
        mixed = mixed_gpus.config_of(cfg)
        room_card = models.hy4_room_due(cfg) if mixed is None else None
    else:
        sampling_defaults = {}
        vcfg = venv = fp = spawn = mixed = room_card = None
        on_demand = False
    svc = Service(None, tok, template,
                  model_name=cfg.get("model_name", "qwen3.8-flash-next"), vision=None,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=a.fit_max_tokens or cfg.get("fit_max_tokens") is True)
    if cfg:   # (refusal ablation's reason when the model cannot have it: Qwen, the Mac engine - "not available")
        svc.ablate_why = models.ablate_choice(cfg).get("why") or ""
    if cfg.get("reasoning_effort") or (svc.template.deepseek and cfg.get("reasoning_effort") is not None):
        svc.default_effort = cfg["reasoning_effort"]    # (checked before the load: checked_config_effort)
        # (#363: DeepSeek's 1..100 budget is a level of its own - it was shown as "none")
        level = (effort_name if svc.template.minimax or getattr(svc.template, "inkling", False) else effort_level)(
            svc.default_effort) or \
            (f"{svc.default_effort} of 100" if type(svc.default_effort) is int
                                                     else "none")
        if getattr(svc.template, "forced_thinking", False):   # (CYBER-FROST: Qwen's words, low / medium / xhigh)
            level = QWEN_EFFORT.get(level, level)
        if getattr(svc.template, "hy4", False) or getattr(svc.template, "ling", False) or \
                getattr(svc.template, "qwen4", False) or getattr(svc.template, "nemochonk", False):
            level = svc.template.effort_shown(svc.default_effort) or level
        print(f"[maya] thinking level when a request names none: {level}"
              f"{'' if level in (svc.default_effort, f'{svc.default_effort} of 100') else f' (the config says {svc.default_effort})'}",
              flush=True)
    svc.think_budget = int(cfg["thinking_budget"] if cfg.get("thinking_budget") is not None else
                           maya_quants.default_thinking_budget(cfg) if a.engine == "maya" else
                           0 if getattr(svc.template, "inkling", False) else 32768)         if (svc.think_end_id is not None or svc.think_close_ids) else 0
    svc.idle_unload_s = idle_unload_setting(cfg, cli=a.idle_unload)
    # GLM-5.3 (glm-dsa): a request that asks for Max itself may think up to 65536 tokens while the budget is the
    # default (the owner, 2026-11-07); a budget the user set applies at every level (Service.think_budget_max)
    svc.think_budget_max = think_budget_at_max(svc.template, cfg, svc.think_budget)
    if svc.think_budget:
        at_max = f", up to {svc.think_budget_max} when a request asks for Max" \
            if svc.think_budget_max > svc.think_budget else ""
        print(f"[maya] thinking budget: {svc.think_budget} tokens{at_max} (then the answer)", flush=True)
    svc.loop_guard = loop_guard_setting(cfg)            # (MAYA_LOOP_GUARD=0 or "loop_guard": false: off)
    if not svc.loop_guard:
        print("[maya] loop guard: off (a request's \"loop_guard\": true turns it on for that request)", flush=True)
    svc.gpu_index = (gpu_list(cfg) or [0])[0]           # the Monitor reads the card the engine runs on (issue #51)
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
    svc.backend = cfg.get("backend")                    # the Monitor's GPU reader: sysfs on AMD/HIP, NVML otherwise
    if cfg.get("backend") == "hip":                      # (Windows: the Monitor finds the engine's cards with its hipInfo)
        from serve import telemetry
        telemetry.HIP_BIN_DIRS = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    svc.model_label = maya_quants.config_label(cfg)     # (configs of every release: by their installer record)
    retired = maya_quants.retired_notice(cfg)
    if retired and not os.environ.get("MAYA_DS4_RETIRED_NOTED"):
        print(f"[maya] {retired}", flush=True)
    svc.ik2_hidden_think = bool(getattr(svc.template, "inkling", False)) and not maya_quants.is_ik2_mini(cfg)
    if cfg.get("mixed_gpus_active") and svc.model_label:   # (the dashboard shows it: both GPUs on)
        svc.model_label += " · AMD + NVIDIA"
    if a.config:
        svc.config_path = str(Path(a.config).resolve())  # a context change from the dashboard is saved there
        p = Path(svc.config_path)                        # the tokens it serves, and what its API would have charged
        svc.savings = savings.Ledger(savings.ledger_path(p), p.name, svc.model, models.quant_label(cfg, p))
    args = [str(x) for x in cfg.get("args") or []]
    tc_flags = ("--glm-pack", "--gguf", "--model", "-m") if models.family(cfg) == "ling" else ("--glm-pack", "--gguf")
    flag = next((f for f in tc_flags if f in args[:-1]), None)   # (Metal: the first GGUF file, no pack; Ling: --gguf/--model/-m)
    if flag:                                            # the model's folder: the parent of the pack or GGUF file
        target_p = Path(args[args.index(flag) + 1]).resolve()
        svc.model_dir = target_p.parent
        tc_src = target_p if (models.family(cfg) == "ling" and target_p.is_file()) else svc.model_dir
        threading.Thread(target=lambda: setattr(svc, "trained_context", trained_context(tc_src)),
                         daemon=True).start()
    elif models.family(cfg) in ("qwen4moe", "nemochonk"):  # (Qwen4 / NemoChonk: the GGUF/FITQ file read in place, --model)
        mf = next((f for f in ("--model", "--gguf", "-m") if f in args[:-1]), None)
        if mf:
            svc.model_dir = Path(args[args.index(mf) + 1]).resolve().parent
        start_trained_context(svc, cfg)
    elif "--pack" in args[:-1]:                         # DeepSeek's pack (its ds4.txt), MiniMax's (mm3.txt); its folder
        svc.trained_context = trained_context_ds4(args[args.index("--pack") + 1])
        svc.pack_model_name = pack_model_name_ds4(args[args.index("--pack") + 1])
        svc.model_dir = Path(args[args.index("--pack") + 1]).resolve().parent
        # (DeepSeek's engine drafts unless --dspark off / none - "none" does not even load the blocks - when the pack
        #  has them; MiniMax's says so itself, INFO dspark=)
        if models.family(cfg) == "deepseek":
            svc.dspark = models.flag(args, "--dspark", "on") not in ("off", "none") and models.ds4_has_drafter(cfg)
            try:
                svc.lookup = int(models.flag(args, "--suffix-draft", "3")) > 0
            except ValueError:
                svc.lookup = True
    if a.config:                                        # the Chat settings shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        try:
            svc.shared = clean_shared_defaults(json.loads(Path(svc.shared_path).read_text(encoding="utf-8")))
            if svc.shared:
                print("[maya] other apps use the Chat settings: " +
                      ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
        except (OSError, ValueError):
            svc.shared = {}
    vlog = (open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None) if a.engine == "maya" and cfg.get("vision") else None
    return {"service": svc, "cfg": cfg, "spawn": spawn, "mixed": mixed, "room_card": room_card,
            "vision": (vcfg, venv, on_demand, fp, vlog)}


def build_runtime(a, cfg, prepared=None):
    """Start the prepared runtime; only process/engine-dependent work remains."""
    prepared = prepare_runtime(a, cfg) if prepared is None else prepared
    svc, cfg = prepared["service"], prepared["cfg"]
    tok = svc.tok
    vcfg, venv, on_demand, fp, vlog = prepared["vision"]
    vcfg_in = cfg.get("vision") or None
    engine = vision = None
    two_gpus = False
    try:
        if a.engine == "maya":
            if vcfg and not on_demand:
                vgpu = vcfg_in.get("gpu") if vcfg_in else None
                print("loading the vision encoder ..." + (f" (GPU {vgpu}, resident)"
                      if isinstance(vgpu, int) and not isinstance(vgpu, bool) else ""), flush=True)
                vision = Vision(vcfg, log=vlog, env=venv)
            print("loading the model (the first start takes a minute or two) ...", flush=True)
            if len(gpu_list(cfg)) > 1 and models.family(cfg) != "ik2":
                print(f"[maya] layer split across GPUs {gpu_list(cfg)} ({cfg.get('layer_split') or 'auto'})", flush=True)
            t0 = time.time()
            exe, argv, cwd, log, engine_env = prepared["spawn"]
            mixed = prepared["mixed"]
            if mixed is not None:
                engine = mixed_gpus.engine_class(StrataEngine, wait_gpu_release, track_spawned)(
                    exe, argv, cwd=cwd, log=log, env=engine_env, mixed=mixed)
            else:
                # (Hy4-Flash under Windows, a card whose CUDA share is not measured yet for this PC and driver: the engine
                #  says at this start how much less free VRAM its choices hold with - the setup and the Models page count
                #  the figure from then on; the start itself is the same)
                room_card = prepared["room_card"]
                eargs = argv + (["--room-report"] if room_card else [])
                engine = StrataEngine(exe, eargs, cwd=cwd, log=log, env=engine_env)
                if room_card:
                    exe_, args_, *rest = engine.spawn             # (a start again: as without the flag)
                    engine.spawn = (exe_, [x for x in args_ if x != "--room-report"], *rest)
                    models.hy4_room_measured(cfg, room_card, engine.info)
            engine.load_s = round(time.time() - t0, 1)      # (the dashboard's estimate of a reload: this start's time)
            two_gpus = bool(getattr(engine, "mixed_on", False))   # (DeepSeek on both GPUs: serve/mixed_gpus.py)
            warn_tight_ram(engine.info.get("arena_mib"))
            if vision is None and not vcfg and engine.info.get("vision") == "ds4":
                # DeepSeek-V4.1: the engine's own vision tower (the checkpoint's); the server resizes the pictures
                vision = ds4_vision.Vision(ds4_vision.Geometry.from_info(engine.info),
                                           picture_dir("maya-ds4-pictures-"), Vision.load)
                room = engine.info.get("vision_room")
                where = (f"{engine.info.get('vision_mib')} MiB kept" if room in (None, "resident") else
                         f"none between pictures, ~{engine.info.get('vision_room_mib')} MiB while one is read, lent by "
                         + {"chunk": "the prompt buffers", "tail": "expert slots", "free": "free memory"}.get(room, room))
                print(f"[maya] images: the model's vision tower runs in the engine (GPU {engine.info.get('vision_gpu')}: "
                      f"{where}), up to {vision.g.max_tokens} tokens a picture", flush=True)
            elif vision is None and not vcfg and engine.info.get("vision") == "ling":
                vision = ling_vision.Vision(ling_vision.Geometry.from_info(engine.info),
                                            Path(tempfile.mkdtemp(prefix="maya-ling-pictures-")), Vision.load)
                where = (f"; no permanent VRAM (~{engine.info.get('vision_room_mib')} MiB lent while encoding)"
                         if engine.info.get("vision_room") == "tail" else "")
                print(f"[maya] images: Ling-3.2-air vision tower runs in the engine, up to {vision.g.max_pixels} pixels "
                      f"({vision.g.max_tokens} tokens) a picture{where}", flush=True)
            elif vision is None and not vcfg and engine.info.get("vision") == "hy4":
                # Hy4-flash: the engine's own vision tower (the mmproj file in its pack); the server resizes the pictures
                vision = hy4_vision.Vision(hy4_vision.Geometry.from_info(engine.info),
                                           picture_dir("maya-hy4-pictures-"), Vision.load)
                # (where a picture's room comes from - the engine's `vision_room`: "chunk" = lent by its prompt buffers)
                where = (f"; no VRAM kept for pictures (~{engine.info.get('vision_room_mib')} MiB while one is read, lent "
                         "by the prompt buffers)" if engine.info.get("vision_room") == "chunk" else "")
                print(f"[maya] images: the model's vision tower runs in the engine, up to {vision.g.max_pixels} pixels "
                      f"({vision.g.max_tokens} tokens for a square one) a picture{where}", flush=True)
            elif vision is None and not vcfg and engine.info.get("vision") == "mm3":
                # MiniMax-M3.1-Flash: the engine's own vision tower; the server resizes the pictures
                vision = mm3_vision.Vision(mm3_vision.Geometry.from_info(engine.info),
                                           picture_dir("maya-mm3-pictures-"), Vision.load)
                print(f"[maya] images: the model's vision tower runs in the engine, up to {vision.g.max_pixels} pixels "
                      f"({vision.g.max_tokens} tokens) a picture", flush=True)
            elif vision is None and not vcfg and engine.info.get("vision") == "qwen4moe":
                # Qwen4 (maya-qwen4moe): the engine's own Qwen3-VL tower, on its CPU, when a picture arrives; the server
                # resizes the pictures and the engine reads their rows at the prompt's image tokens (serve/qwen4moe_vision.py)
                vision = qwen4moe_vision.Vision(qwen4moe_vision.Geometry.from_info(engine.info),
                                                picture_dir("maya-qwen4moe-pictures-"), Vision.load)
                where = ("on the GPU while a picture is read (CPU fallback)"
                         if engine.info.get("vision_on") == "gpu" else "on the CPU")
                print(f"[maya] images: Qwen4's vision tower runs in the engine, {where}, up to {vision.g.max_pixels} "
                      f"pixels ({vision.g.max_tokens} tokens) a picture; nothing of it is kept on a GPU", flush=True)
            elif vision is None and not vcfg and engine.info.get("vision") == "nemochonk":
                # NemoChonk (maya-nemochonk): on-demand Pixtral vision tower (zero persistent VRAM)
                vision = nemochonk_vision.Vision(nemochonk_vision.Geometry.from_info(engine.info),
                                                 picture_dir("maya-nemochonk-pictures-"), Vision.load)
                print(f"[maya] images: NemoChonk's vision tower runs in the engine on demand (0 MiB resident), up to "
                      f"{vision.g.max_size}x{vision.g.max_size} ({vision.g.max_tokens} tokens) a picture", flush=True)
            elif vision is None and not vcfg and engine.info.get("vision") == "off":
                # (DeepSeek-V4.1: its tower did not load - the engine's NOTE line above says why; no pictures offered)
                print("[maya] images: OFF - pictures are refused until the vision tower loads (see the line above)",
                      flush=True)
            if on_demand:
                lent = int(engine.info.get("vision_lend") or 0)
                if lent > 0:
                    vision = Vision(vcfg, log=vlog, env=venv, start=False)
                    vision.lend = lambda: engine.command("VLEND", "VLENT")
                    vision.reclaim = lambda: engine.command("VRECLAIM", "VRECLAIMED")
                    print(f"[maya] images: the vision encoder starts when a picture arrives, in {lent / 2**30:.2f} GB "
                          "the model lends it", flush=True)
                elif models.family(cfg) == "ik2":
                    # Inkling 2 (maya-ik2 lends no memory, and its plan keeps none for pictures): the encoder starts when
                    # a picture arrives - on the GPU when its free memory then holds what the encoder measured, else on
                    # the CPU - and ends once the request's pictures are read
                    need, gi = fp[1], (gpu_list(cfg) or [0])[0]
                    free_of = amd_gpu_free_bytes if cfg.get("backend") == "hip" else gpu_free_bytes   # (AMD: sysfs)
                    vision = Vision(vcfg, log=vlog, env=venv, start=False)
                    vision.room = lambda: (free_of(gi) or 0) >= need
                    vision.cpu_threads = max(1, (os.cpu_count() or 2) // 2)
                    free = free_of(gi)
                    print(f"[maya] images: the vision encoder starts when a picture arrives - on GPU {gi} while "
                          f"{need / 2**30:.2f} GB of it is free ({(free or 0) / 2**30:.2f} GB now), else on the CPU; "
                          "no VRAM kept for it", flush=True)
                else:   # the model's GPU memory is too small to lend that much (or an engine without lending)
                    print("[maya] images: the model cannot lend the vision encoder its GPU memory here - the encoder "
                          "runs on the CPU", flush=True)
                    vision = Vision(dict(vcfg, gpu=False), log=vlog, env=venv)
        else:
            engine, vision, sampling_defaults = MockEngine(tok, a.script or [
                "Thinking about it.</think>\n\nHello from the mock engine."],
                tok_s=float(os.environ.get("MAYA_MOCK_TOK_S") or 0) or None), None, {}
        svc.engine, svc.vision = engine, vision
        if getattr(engine, "multi", 0) > 1:                 # n conversations at once: n places in the FIFO
            svc.fifo.set_capacity(engine.multi)
            print(f"[maya] {engine.multi} conversations at once (--parallel)", flush=True)
        if svc.q4_turns is not None:
            svc.stop_ids, svc.eos_ids = qwen4moe_chat.stop_sets(svc.tok, getattr(engine, "info", None), svc.stop_ids)
        if not svc.has_think_budget:
            svc.think_budget = svc.think_budget_max = 0
        if two_gpus and not cfg.get("mixed_gpus_active") and svc.model_label:
            svc.model_label += " · AMD + NVIDIA"
        return svc
    except BaseException as failure:
        cleanup_errors = []
        for resource in (vision, engine):
            # Failed construction owns these pipes exclusively. Abort before
            # close(): normal close may block forever writing to hung stdin.
            # QUIT still gets a bounded chance to flush the new engine's cache.
            # Keep raw handles: close() may reset them or itself raise.
            processes = [getattr(resource, name, None) for name in ('proc', 'part')]
            for proc in processes:
                try:
                    runtime_process.abort(proc)
                except BaseException as error:
                    cleanup_errors.append(error)
            try:
                if hasattr(resource, 'close'):
                    resource.close()
            except BaseException as error:
                failure.add_note(f'runtime cleanup: {error!r}')
        if vlog is not None:
            try:
                vlog.close()
            except BaseException as error:
                failure.add_note(f'runtime log cleanup: {error!r}')
        if cleanup_errors:
            raise cleanup_errors[0] from failure
        raise



def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "maya", "strata"], default="mock")   # (strata: the old name, kept for older scripts)
    ap.add_argument("--config", help="maya engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network (set an API key); also \"host\" in the config")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help='unload the model after this many seconds without requests, so other programs can use the GPU '
                         'memory and the RAM; the next request loads it again (also "idle_unload_s" in the config; '
                         '0: never)')
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(default: reject with 400, like llama.cpp; also \"fit_max_tokens\": true in the config)")
    ap.add_argument("--api-key", default=os.environ.get("MAYA_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer *** or x-api-key); several separated by "
                         "commas; also $MAYA_API_KEY")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); the web app's chat can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--parent-pipe", action="store_true",
                    help="stdin is a pipe from the program that started this server (maya.py), open while it runs: "
                         "when it closes - that program ended, however it ended - the server stops as on Ctrl+C "
                         "(on Linux also when its parent process ends)")
    a = ap.parse_args()
    clean_stale_picture_dirs()
    stop = threading.Event()
    stop_signals(stop)                                  # before any engine starts (#1181); ends it if one comes then
    if a.engine == "strata":
        a.engine = "maya"
    maya_names.alias_env(os.environ)   # (MAYA_* settings under the names the code and the engine read)
    cfg = maya_names.env_in(json.loads(Path(a.config).read_text(encoding="utf-8-sig"))) if a.config else {}   # (a BOM: Notepad)
    listener_cfg = cfg
    listener_path = os.environ.get("MAYA_LISTENER_CONFIG") if _LISTEN_SOCK is not None else None
    if listener_path:
        # Fail closed if recovery loses its listener policy. A remembered model
        # never supplies listener authorization, UI or management defaults.
        listener_cfg = maya_names.env_in(json.loads(Path(listener_path).read_text(encoding="utf-8-sig")))
    apply_server_env(listener_cfg)
    if not isinstance(sys.stdout, StampedStdout):       # (#783: a time before each [maya] line, in the log too)
        sys.stdout = StampedStdout(sys.stdout)
    # the server's own lines go to the run's log as well (the engine writes its stderr there): a run whose terminal
    # was closed leaves the record a stuck queue needs (MAYA_SERVER_LOG=0 keeps them on the terminal only)
    _srv_log = os.environ.get("MAYA_SERVER_LOG")
    if _srv_log is None:
        _srv_log = str(cfg.get("log") or "")
    if _srv_log.strip().lower() not in ("", "0", "off", "no", "false", "none"):
        tee_server_log(_srv_log)
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    a.host = a.host or listener_cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    if not _LISTEN_SOCK:                                # (socket activation (maya.socket): systemd holds the port -
        try:                                            #  nothing to check, and a throwaway Server here would bind
            # before the minutes of loading: is the port free?
            Server((a.host, a.port), BaseHTTPRequestHandler).server_close()   # ... and CLOSE _LISTEN_SOCK via server_bind
        except OSError:
            ap.error(f"port {a.port} is already in use - is Maya (or another server) already running? "
                     f"Close it, or start this one with a different --port")
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    for k_ in ("MAYA_PROMPT_MEMO", "MAYA_MONITOR_PROMPTS", "MAYA_TURN_TRACE", "MAYA_HOLD_S", "MAYA_HOLD_MAX", "MAYA_DRAIN_S",
               "MAYA_MODEL_BATCH", "MAYA_MODEL_BATCH_MAX", "MAYA_MODEL_BATCH_WAIT_S"):
        if isinstance(listener_cfg.get("env"), dict) and maya_names.read_as(k_) in listener_cfg["env"]:
            os.environ[k_] = str(listener_cfg["env"][maya_names.read_as(k_)])
    globals()["TURN_TRACE"] = os.environ.get("MAYA_TURN_TRACE", "") not in ("", "0")
    hub = hub_from_config(listener_cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    svc = build_runtime(a, cfg)
    engine, vision = svc.engine, svc.vision
    if a.config:
        if model_switching_enabled(listener_cfg):
            svc.enable_residency(a)
        p = Path(svc.config_path)
        threading.Thread(target=svc.finish_delete, daemon=True).start()   # (the model before, if the page deleted it)
        kept = jobs_load(p.parent / "answers")          # the web chat's answers of the last day survive a restart
        if kept:
            print(f"[maya] {kept} web-chat answer(s) of the last day kept for the page (answers/)", flush=True)
    svc.model_management = model_management_setting(listener_cfg)   # ("model_management": true: llama.cpp's load/unload/sse)
    if svc.model_management:
        print("[maya] model management: on (/models/load, /models/unload, /models/sse)", flush=True)
    svc.web_ui = web_ui_setting(listener_cfg)                    # ("web_ui": false or MAYA_WEB_UI=0: the API only, #1089)
    if not svc.web_ui:
        print("[maya] web page: off (\"web_ui\": false - /, /web/ and /fonts/ answer 404; the API as before)", flush=True)
    svc.api_key = a.api_key or listener_cfg.get("api_key", "")
    try:
        svc.cors_origins = parse_cors_origins(listener_cfg.get("cors_origins"))
    except ValueError as e:
        raise SystemExit(f"config: {e}")
    if svc.cors_origins:
        print("[maya] browser pages allowed to call /v1/* (CORS): " + ", ".join(svc.cors_origins), flush=True)
    if hub is not None:
        import atexit
        svc.mcp = hub
        print(f"[maya] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for the web app's "
              f"chat: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Strata started end with it
    httpd = serve(svc, host=a.host, port=a.port)
    svc.start_idle_unload()
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
    print(f"ready: http://{here}:{a.port}/v1  (OpenAI: /v1/chat/completions, /v1/responses, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if vision else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    if svc.web_ui:
        print(f"       open http://{here}:{a.port}/ in a browser to chat; close this window to stop the model", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{a.port}/   (API: http://{ip}:{a.port}/v1)" if svc.web_ui else
                  f"       from other devices: http://{ip}:{a.port}/v1", flush=True)
        if not ips:
            print("       from other devices: http://<this PC's IP address>:" + str(a.port) + ("/" if svc.web_ui else
                                                                                               "/v1"), flush=True)
        if not svc.api_key:
            print("       WARNING: no API key - anyone on your network can use this model. Add \"api_key\": \"...\" "
                  "to the config (clients send it as their API key; the web page asks for it)", flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Maya " + str(a.port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(a.port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    if a.open and svc.web_ui:
        import webbrowser
        webbrowser.open(f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}/")
    # SIGTERM (llama-swap's cmdStop, systemd), SIGHUP (the terminal closed), Ctrl+C, Windows' Ctrl+Break and - with
    # --parent-pipe - the end of maya.py (watch_parent) end the server alike: the engine gets QUIT and time to keep its
    # conversation.  A second signal while that runs (systemd signals the whole group, then the supervisor again) is
    # ignored instead of cutting it short - except a second Ctrl+C, which ends the server at once (the engine then ends
    # when its input closes).
    _STARTING[0] = False                                # (the signals were installed before the engine started)
    if a.parent_pipe:
        watch_parent(lambda why: request_stop(stop, why))
    try:
        wait_for_stop(stop)
    except KeyboardInterrupt:
        request_stop(stop, "Ctrl+C")
    try:
        httpd.shutdown()
        # a request in progress is wrapped up, not dropped: its thinking is closed and it answers, for up to
        # MAYA_ENGINE_WRAP_S seconds (40), so the client still gets an answer and the turn ends; past that it is cut.
        # Requests still queued are refused. Then the engine ends (and keeps its conversation).
        svc.stopping = True
        engine, vision = svc.engine, svc.vision
        wrap_s = float(os.environ.get("MAYA_ENGINE_WRAP_S", "40") or 0)
        if wrap_s > 0 and hasattr(engine, "wrap") and svc.status.get("busy"):
            print(f"[maya] stopping: the request in progress closes its thinking and answers (up to {wrap_s:.0f} s)",
                  flush=True)
            engine.wrap()
            if svc.fifo.acquire(timeout=wrap_s):
                svc.fifo.release()
                print("[maya] stopping: the request in progress finished", flush=True)
            else:
                print(f"[maya] stopping: the answer was not done after {wrap_s:.0f} s - cut there", flush=True)
                engine.cut()
                # the cut request ends at its next step (DONE, or an error if the engine died): only then QUIT, so its
                # last lines are read by the request and not by close()
                with svc.fifo:
                    pass
        if hasattr(engine, "close"):
            engine.close()
        if vision:
            vision.close()
        if hub is not None:
            hub.close()
    except KeyboardInterrupt:                          # a second Ctrl+C: at once
        print("[maya] stopped at once: the engine ends as its input closes", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
