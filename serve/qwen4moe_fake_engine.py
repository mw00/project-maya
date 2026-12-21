#!/usr/bin/env python3
# Project Maya - qwen4moe
"""serve/qwen4moe_fake_engine.py - a stand-in for `maya-qwen4moe --serve` that speaks docs/qwen4moe/PROTOCOL.md
without a model, so the server's Qwen4 path (serve/test_qwen4moe_api.py) and the contract test itself
(serve/test_qwen4moe_contract.py) run in CPU CI.  Python's standard library only (jinja2 is not needed).

    qwen4moe_fake_engine.py --serve --model <file.gguf> [--max-context N] [the engine's other flags]
    qwen4moe_fake_engine.py --wrapper DIR       write DIR/maya-qwen4moe(.bat): an engine exe that runs this file with
                                                this Python, and print its path (MAYA_TEST_Q4_ENGINE for the contract
                                                test: serve/test_qwen4moe_api.py runs it so)

What it does, as the protocol's day one (PROTOCOL.md 10.2) asks of the engine:
  start    the GGUF's key/value section is read (no tensor data); a qwen4exp MoE file is Qwen4 by plan 2.3's signals
           (tokenizer.ggml.pre "qwen4", the template's thinking-off <think></think> or its <|im_start|>tool turn, trunk
           layers other than 48), else it is Qwen3.8-Flash-Next and refused (exit code 2, as another architecture or a
           dense file); a file without tensors fails to load (exit code 1).  stderr: the engine's start lines (9.4);
           stdout: INFO (engine_kind=qwen4moe, eos= llama.cpp's end-of-generation set of 4.4, logprobs=20, ...), then
           READY <context> stop pause.  The command line of 10.1, GLM's flags taken and ignored (1.1), exit code 2 for
           anything else.
  GEN      every key of 3.2 checked as 4.9 says (ERR + DONE cancel in one write), unknown keys ignored; PP per prompt
           chunk, T, LP (logprobs=<n>), STAT every 8th token, the 10-field DONE, the `qwen4moe serve:` log line.
           GENI is refused (text only).
  control  STOP, PAUSE [keep], WRAP (think_end next), QUIT and the end of stdin, at the next step; strays ignored;
           VLEND / VRECLAIM / anything else: ERR alone.  A closed stdout ends it with exit code 1.
  cache    7.2's rule: the live state (prompt + written, the last token not read) and restore points at len(prompt) - 1,
           every MAYA_Q4_SNAPSHOT_EVERY tokens and at the GEN's marks= / tail= / shared= positions, bounded by
           MAYA_Q4_SNAPSHOTS and MAYA_Q4_SNAPSHOT_MIB (the bytes a point holds are modelled: 1 MiB of recurrent state
           and 4 KiB of K/V a token); DONE's `reused` is exact.  cold=1 or MAYA_Q4_NO_REUSE=1: nothing reused (7.2).
           MAYA_Q4_SLOT_KEEP=1: a conversation a prompt cuts is set aside and taken back (7.3), and the live one and
           the kept ones are written to MAYA_Q4_SLOT_FILE at QUIT as the fake's own JSON and read at the next start.

What it writes (one of three, per request):
  the model     the default: a deterministic stand-in - each next token's logits are a function of the token history
                (a hash of the last 4 ids and the position), special tokens 10 lower - with llama.cpp's samplers in
                its order (logit_bias, penalties, top_k, top_p, min_p, temperature, a seeded draw), so greedy and
                seeded answers repeat whatever the cache held, and LP lines are the log-softmax of that row.
  a script      MAYA_Q4_FAKE_SCRIPT=<file>: a JSON list of answers, each a list of token ids (or {"answers": [...]}:
                its other keys are not read, so a test can make a file it wrote before new again).  The file is read
                at every GEN; the k-th GEN since its text last changed gets the k-th answer (the last repeats).  An
                answer's tokens are written in order (at the top of their row: LP lines say so); one the request bans
                (logit_bias -100 or below) is left out, and an answer used up goes on as the model, so ignore_eos and
                max_tokens behave as with a model.  The think budget and WRAP force think_end as the engine does,
                and the answer then goes on after its own think_end.
  echo          MAYA_Q4_FAKE_ECHO=1: the prompt's last user turn written back (after think_end when the prompt ends
                inside the reasoning), then <|im_end|>.
MAYA_Q4_FAKE_RECORD=<file>: one JSON line per request (the GEN line, its keys and ids, every line written, reused,
finish, the control lines it got) - the tests read what the engine was given from there.  MAYA_Q4_FAKE_TOKEN_MS (1)
and MAYA_Q4_FAKE_CHUNK_MS (5): the wall time a token and a prompt chunk take, so a STOP has a step to land on.  The
figures in PP / STAT / DONE are the modelled clock (20,000 prompt tokens and 1,000 written tokens a second), so the
server's timings come out the same every run.
"""
from __future__ import annotations

import json
import math
import os
import queue
import random
import struct
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    VERSION = "fake-" + (ROOT / "VERSION").read_text(encoding="utf-8").strip()
except OSError:
    VERSION = "fake-0"
NAME = "maya-qwen4moe"
# the engine's --version prints this as its second line: the Attribution Notice of its licence (LICENSES.md)
ATTRIBUTION = "Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya"
LOGPROBS_MAX = 20                 # INFO logprobs=: the most alternatives an LP line lists (TOP_LOGPROBS_MAX)
CTX_SLACK = 8                     # the server's room check: len(ids) + max_new + 8 <= context (PROTOCOL.md 1.4)
CHUNK_DEFAULT = 512               # prompt tokens a chunk (one PP line each), --prefill-chunk / --prefill auto
CONTEXT_CAP = 32768               # the default context: min(this, <arch>.context_length)
SPECIAL_OFFSET = -10.0            # the model's logits of control tokens: below every ordinary token's
NO_CHANCE = "-9999"               # an LP figure for a token that cannot be picked (LOGPROB_FLOOR)
PROMPT_TOK_S, DECODE_TOK_S = 20000.0, 1000.0    # the modelled clock
STATE_BYTES, KV_TOKEN_BYTES = 1 << 20, 4 << 10  # a restore point: the recurrent state, and K/V a token (f16)
GLM_FLAGS = ("--vram-reserve-mib", "--expert-cache", "--kv-streaming", "--kv-resident", "--dflash")
CPU_ONLY_FLAGS = ("--gpus", "--reserve-gb", "--layer-split", "--profile")
ENDING = frozenset(("STOP", "PAUSE", "QUIT"))   # the control lines that end a request at its next step

# llama.cpp's end-of-generation set (src/llama-vocab.cpp at c1ba741d, PROTOCOL.md 4.4): what each role is found by
DEFAULT_EOS = {"gpt2": 11, "hybriddna": 11, "whitespace": 11, "llama": 2, "plamo2": 2, "plamo3": 2, "t5": 1}
ROLE_TEXTS = {
    "eot": ("<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "<EOT>",
            "_<EOT>", "[EOT]", "<｜end▁of▁sentence｜>", "<end_of_utterance>"),
    "eom": ("<|eom_id|>",),
    "fim_pad": ("<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"),
    "fim_rep": ("<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"),
    "fim_sep": ("<|file_sep|>", "<|plamo:file_separator|>"),
}
ROLE_KEYS = {"eos": "eos_token_id", "eot": "eot_token_id", "eom": "eom_token_id", "fim_pad": "fim_pad_token_id",
             "fim_rep": "fim_rep_token_id", "fim_sep": "fim_sep_token_id"}
END_TEXTS = frozenset(("<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>",
                       "<|calls|>", "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>",
                       "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>", "<eos>", "<turn|>",
                       "<|tool_response>", "<｜end▁of▁sentence｜>", "[e~[", "<|ifm|im_end|>"))
FLINT_END_TEXTS = ("<|user|>", "<|observation|>")


class StartError(Exception):
    """A start that cannot go on: the message is the log's last line, `code` the exit code (1.6)."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------------------------------------ the GGUF header
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_gguf(path) -> tuple[dict, int]:
    """A little-endian GGUF's key/value pairs and its tensor count (versions 2 and 3; no tensor data is read)."""
    with open(path, "rb") as f:
        data = f.read(1 << 20)
        pos = 0

        def need(n):
            nonlocal data
            while len(data) - pos < n:
                more = f.read(max(n, 1 << 20))
                if not more:
                    raise ValueError("the file ends inside its header")
                data += more

        def take(code):
            nonlocal pos
            size = struct.calcsize("<" + code)
            need(size)
            v = struct.unpack_from("<" + code, data, pos)[0]
            pos += size
            return v

        def text():
            nonlocal pos
            n = take("Q")
            need(n)
            s = data[pos:pos + n].decode("utf-8", "replace")
            pos += n
            return s

        def value(t):
            nonlocal pos
            if t in _SCALARS:
                return take(_SCALARS[t])
            if t == 8:
                return text()
            if t == 9:
                et, n = take("I"), take("Q")
                if et in _SCALARS:
                    size = struct.calcsize("<" + _SCALARS[et])
                    need(n * size)
                    out = list(struct.unpack_from(f"<{n}{_SCALARS[et]}", data, pos))
                    pos += n * size
                    return out
                return [value(et) for _ in range(n)]
            raise ValueError(f"a value of GGUF type {t}")

        need(8)
        if data[:4] != b"GGUF":
            raise ValueError("not a GGUF file")
        pos = 4
        version = take("I")
        if version not in (2, 3):
            raise ValueError(f"GGUF version {version}")
        n_tensors, n_kv = take("Q"), take("Q")
        md = {}
        for _ in range(n_kv):
            key = text()
            md[key] = value(take("I"))
        return md, n_tensors


def end_set(md: dict) -> tuple[list[int], list[str]]:
    """llama.cpp's end-of-generation ids for the GGUF's vocabulary (PROTOCOL.md 4.4) and warnings for the log."""
    tokens = md.get("tokenizer.ggml.tokens") or []
    n = len(tokens)
    model = str(md.get("tokenizer.ggml.model", "gpt2"))
    notes = []
    if model in ("no_vocab", "none"):
        return [], notes
    by_text = {}
    for i, t in enumerate(tokens):
        by_text.setdefault(t, i)
    ids = {}
    if model in DEFAULT_EOS and DEFAULT_EOS[model] < n:
        ids["eos"] = DEFAULT_EOS[model]
    for role, key in ROLE_KEYS.items():
        v = md.get("tokenizer.ggml." + key)
        if isinstance(v, bool) or not isinstance(v, int):
            continue
        if 0 <= v < n:
            ids[role] = v
        else:
            notes.append(f"tokenizer.ggml.{key} {v} is outside the vocabulary ({n} tokens): the default stays")
    for role, texts in ROLE_TEXTS.items():
        if role not in ids:
            found = [by_text[t] for t in texts if t in by_text]
            if found:
                ids[role] = min(found)
                if len(found) > 1 and role.startswith("fim"):     # (llama.cpp's pick: its hash map's order)
                    notes.append(f"{role}: {len(found)} texts in the vocabulary, the lowest id {min(found)} taken")
    eog = {ids[r] for r in ("fim_pad", "fim_rep", "fim_sep", "eos", "eot", "eom") if r in ids}
    texts = END_TEXTS | (frozenset(FLINT_END_TEXTS) if md.get("tokenizer.ggml.pre") == "flint" else frozenset())
    eog |= {i for i, t in enumerate(tokens) if t in texts}
    held = {tokens[i]: i for i in eog}
    if "<|end|>" in held and (("<|return|>" in held and "<|call|>" in held) or
                              ("<|calls|>" in held and "<|flush|>" in held)):
        eog.discard(held["<|end|>"])
    if "</s>" in held and ('<rfl:parameter name="' in by_text or "<|tool_response>" in held or "<|plamo:eos|>" in held):
        eog.discard(held["</s>"])
    return sorted(eog), notes


def compact_think(tmpl: str) -> bool:
    """The PR's probe read from the template's text: after its last add_generation_prompt, thinking off writes
    <think></think> (or both tags as whole string literals)."""
    if "<think>" not in tmpl:
        return False
    at = tmpl.rfind("add_generation_prompt")
    tail = tmpl if at < 0 else tmpl[at:]
    if "<think></think>" in tail:
        return True
    return all(f"'{s}'" in tail or f'"{s}"' in tail for s in ("<think>", "</think>"))


def tool_turn(tmpl: str) -> bool:
    """`<|im_start|>tool` not followed by a letter, a digit or '_' (Qwen4's tool turn, not a tool_response one)."""
    at = tmpl.find("<|im_start|>tool")
    while at >= 0:
        nxt = tmpl[at + 16:at + 17]
        if not (nxt.isascii() and (nxt.isalnum() or nxt == "_")):
            return True
        at = tmpl.find("<|im_start|>tool", at + 1)
    return False


def qwen4_signal(md: dict, trunk: int) -> str | None:
    """Plan 2.3: what makes a qwen4exp MoE file Qwen4, in the engine's words; None for Qwen3.8-Flash-Next."""
    tmpl = str(md.get("tokenizer.chat_template") or "")
    if md.get("tokenizer.ggml.pre") == "qwen4":
        return 'decided by tokenizer.ggml.pre "qwen4"'
    if compact_think(tmpl):
        return "decided by the chat template's text (with thinking off it writes <think></think>)"
    if tool_turn(tmpl):
        return "decided by the chat template (it has the <|im_start|>tool turn)"
    if trunk != 48:
        return f"decided by the trunk layers ({trunk}; Qwen3.8 has 48)"
    return None


# ------------------------------------------------------------------------------------------------ the command line
class Options:
    def __init__(self):
        self.model = None
        self.context = None
        self.kv = "f16"
        self.drafting = "auto"
        self.cpu_threads = None
        self.chunk = CHUNK_DEFAULT
        self.cal_file = None
        self.parallel = 1
        self.eos = None
        self.glm = []                 # (flag, value) of GLM's flags, in order
        self.cpu_only = []            # (flag, value) of the GPU flags the CPU path does not use
        self.cvec = False             # a control vector is loaded (--control-vector*): INFO cvec=1
        self.ablate = False           # a refusal direction is loaded (--ablate): INFO ablate=1 ablate_default=N
        self.ablate_default = True    # --ablate-default on|off


def whole(flag: str, v: str, least: int = 1) -> int:
    if not v.isdigit() or int(v) < least:
        raise StartError(f"{flag} {v}: a whole number {least} or more was expected", 2)
    return int(v)


def parse_args(argv: list[str]) -> Options:
    """PROTOCOL.md 10.1: every value is the next argument, the last of a repeated flag (or its alias) wins."""
    o = Options()
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--serve":
            i += 1
            continue
        known = ("--model", "--gguf", "-m", "--max-context", "--ctx", "--kv", "--drafting", "--cpu-threads",
                 "--prefill-chunk", "--prefill", "--cal-file", "--parallel", "--eos", "--control-vector",
                 "--control-vector-scaled", "--cvec-mode", "--cvec-dir", "--ablate", "--ablate-default",
                 "--ablate-layer", "--ablate-scale", "--control-vector-layer-range") + GLM_FLAGS + CPU_ONLY_FLAGS
        if a == "--control-vector-layer-range":   # (two values; the fake has no layers to steer)
            if i + 2 >= len(argv) or not argv[i + 1].isdigit() or not argv[i + 2].isdigit():
                raise StartError(f"{a} needs the first and the last layer", 2)
            i += 3
            continue
        if a not in known:
            raise StartError(f"{a}: not a flag this engine takes", 2)
        if i + 1 >= len(argv):
            raise StartError(f"{a} needs a value", 2)
        v = argv[i + 1]
        i += 2
        if a in ("--model", "--gguf", "-m"):
            o.model = v
        elif a in ("--max-context", "--ctx"):
            o.context = whole(a, v)
        elif a == "--kv":
            if v not in ("f16", "fp16", "q8"):
                raise StartError(f"--kv {v}: f16 or q8", 2)
            o.kv = "q8" if v == "q8" else "f16"
        elif a == "--drafting":
            if v not in ("auto", "off", "mtp"):
                raise StartError(f"--drafting {v}: auto, off or mtp", 2)
            o.drafting = v
        elif a == "--cpu-threads":
            o.cpu_threads = whole(a, v)
        elif a == "--prefill-chunk":
            o.chunk = whole(a, v)
        elif a == "--prefill":
            o.chunk = CHUNK_DEFAULT if v == "auto" else whole(a, v)
        elif a == "--cal-file":
            o.cal_file = v
        elif a == "--parallel":
            o.parallel = whole(a, v)
        elif a == "--eos":
            parts = v.split(",")
            if not v or not all(p.isdigit() for p in parts):
                raise StartError(f"--eos {v}: ids separated by commas", 2)
            o.eos = sorted({int(p) for p in parts})
        elif a in ("--control-vector", "--control-vector-scaled"):
            if not v:
                raise StartError(f"{a} needs a file", 2)
            o.cvec = True
        elif a == "--cvec-mode":
            if v not in ("add", "project"):
                raise StartError(f"--cvec-mode {v}: add or project", 2)
        elif a == "--cvec-dir":
            if v != "per-layer" and not (v.startswith("single:") and v[7:].isdigit() and int(v[7:]) >= 1):
                raise StartError(f"--cvec-dir {v}: per-layer or single:L", 2)
        elif a == "--ablate":
            if not v:
                raise StartError("--ablate needs a file", 2)
            o.ablate = True
        elif a == "--ablate-default":
            if v not in ("on", "off"):
                raise StartError(f"--ablate-default {v}: on or off", 2)
            o.ablate_default = v == "on"
        elif a == "--ablate-layer":
            whole(a, v)
        elif a == "--ablate-scale":
            try:
                x = float(v)
            except ValueError:
                x = 0.0
            if not (x > 0.0):
                raise StartError(f"--ablate-scale {v}: a number above 0", 2)
        elif a in GLM_FLAGS:
            o.glm.append((a, v))
        else:
            o.cpu_only.append((a, v))
    if not o.model:
        raise StartError("no --model <file.gguf>", 2)
    return o


def env_int(name: str, default: int, low: int, high: int, log) -> int:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    if v.isdigit() and low <= int(v) <= high:
        return int(v)
    log(f"{NAME}: WARNING - {name}={v} is not a number from {low} to {high}; using {default}")
    return default


# ------------------------------------------------------------------------------------------------ requests
class Refused(Exception):
    """A GEN line the engine does not run: its ERR message (4.9)."""


def real(key: str, v: str) -> float:
    try:
        x = float(v)
        struct.pack("<f", x)              # (finite as a float: 1e39 overflows)
    except (ValueError, OverflowError):
        raise Refused(f"{key}={v} is not a number") from None
    if not math.isfinite(x):
        raise Refused(f"{key}={v} is not finite")
    return x


def integer(key: str, v: str) -> int:
    s = v[1:] if v[:1] in "+-" else v
    if not s.isdigit():
        raise Refused(f"{key}={v} is not a whole number")
    return int(v)


def token_id(key: str, v: str, n_vocab: int) -> int:
    if not v.isdigit() or int(v) >= n_vocab:
        raise Refused(f"{key}: {v} is not an id of the vocabulary ({n_vocab} tokens)")
    return int(v)


class Slot:
    """A GEN line read whose DONE is not written yet: the control lines that reached it (PROTOCOL.md 5).  The reader
    thread makes it when it reads the line, so a STOP in the same write as its GEN finds it."""

    def __init__(self):
        self.flags = set()                # STOP, PAUSE, WRAP, QUIT
        self.controls = []                # the lines as they came ("PAUSE keep", ...)


class Request:
    """One GEN line, parsed and checked (PROTOCOL.md 3.1, 3.2, 4.9)."""

    def __init__(self, line: str, n_vocab: int, context: int, slot: Slot | None = None):
        self.line = line
        slot = slot or Slot()
        self.flags, self.controls = slot.flags, slot.controls
        f = line.split()
        self.geni = f[0] == "GENI"
        ids_text = f[-1].split(",") if len(f) >= 3 else []
        if len(f) < 3:
            raise Refused("a GEN line needs max_new and the prompt's ids")
        if not f[1].isdigit() or int(f[1]) < 1:
            raise Refused(f"max_new {f[1]} is not a whole number 1 or more")
        self.max_new = int(f[1])
        fields = f[2:-2] if self.geni else f[2:-1]
        if self.geni:
            raise Refused("this engine reads no pictures (text only): GENI is refused")
        self.keys = {}
        for x in fields:
            k, eq, v = x.partition("=")
            if not eq or not k:
                raise Refused(f"{x!r} is not key=value")
            self.keys[k] = v
        if not ids_text or any(x == "" for x in ids_text):
            raise Refused("the prompt has no ids (or an empty one)")
        for x in ids_text:
            if not x.isdigit() or int(x) >= n_vocab:
                raise Refused(f"{x} is not an id of the vocabulary ({n_vocab} tokens)")
        self.ids = [int(x) for x in ids_text]
        k = self.keys
        self.temperature = real("temperature", k["temperature"]) if "temperature" in k else 0.0
        self.top_p = real("top_p", k["top_p"]) if "top_p" in k else 1.0
        self.top_k = integer("top_k", k["top_k"]) if "top_k" in k else 0
        self.min_p = real("min_p", k["min_p"]) if "min_p" in k else 0.0
        self.seed = None
        if "seed" in k:
            if not k["seed"].isdigit():
                raise Refused(f"seed={k['seed']} is not decimal digits")
            self.seed = int(k["seed"]) % (1 << 64)
        self.repeat = real("penalty_repeat", k["penalty_repeat"]) if "penalty_repeat" in k else 1.0
        if self.repeat <= 0:
            raise Refused(f"penalty_repeat={k['penalty_repeat']} must be above 0")
        self.freq = real("penalty_freq", k["penalty_freq"]) if "penalty_freq" in k else 0.0
        self.present = real("penalty_present", k["penalty_present"]) if "penalty_present" in k else 0.0
        self.last_n = integer("penalty_last_n", k["penalty_last_n"]) if "penalty_last_n" in k else 64
        if self.last_n < -1:
            raise Refused(f"penalty_last_n={k['penalty_last_n']} is below -1")
        self.bias = {}
        if k.get("logit_bias"):
            for entry in k["logit_bias"].split(","):
                i, sep, b = entry.partition(":")
                if not sep:
                    raise Refused(f"logit_bias entry {entry!r} has no :<bias>")
                tid = token_id("logit_bias", i, n_vocab)
                try:
                    x = float(b)
                except ValueError:
                    raise Refused(f"logit_bias {entry!r}: the bias is not a number") from None
                if math.isnan(x):
                    raise Refused(f"logit_bias {entry!r}: the bias is not a number")
                try:
                    struct.pack("<f", x)
                except OverflowError:
                    x = math.copysign(math.inf, x)
                self.bias[tid] = x
        self.cvec, self.ablate = True, False   # absent: cvec on, ablate as the engine's default says
        if "cvec" in k:
            if k["cvec"] not in ("0", "1"):
                raise Refused(f"cvec={k['cvec']}: 0 or 1")
            self.cvec = k["cvec"] == "1"
        if "ablate" in k:
            if k["ablate"] not in ("0", "1"):
                raise Refused(f"ablate={k['ablate']}: 0 or 1")
            self.ablate = k["ablate"] == "1"
        self.logprobs = None
        if "logprobs" in k:
            v = k["logprobs"]
            if not v.isdigit() or int(v) > LOGPROBS_MAX:
                raise Refused(f"logprobs={v}: a whole number from 0 to {LOGPROBS_MAX}")
            self.logprobs = int(v)
        self.think_budget = None
        if "think_budget" in k:
            if integer("think_budget", k["think_budget"]) < 0:
                raise Refused(f"think_budget={k['think_budget']} is below 0")
            self.think_budget = int(k["think_budget"])
        self.think_end = token_id("think_end", k["think_end"], n_vocab) if "think_end" in k else None
        self.think_also = token_id("think_end_also", k["think_end_also"], n_vocab) if "think_end_also" in k else None
        # the soft close (PROTOCOL.md 6.4): a boundary past think_soft closes the reasoning there
        self.think_soft = None
        if "think_soft" in k:
            v = integer("think_soft", k["think_soft"])
            if v < 0:
                raise Refused(f"think_soft={k['think_soft']} is below 0")
            self.think_soft = v
        self.think_stop, self.think_weak, self.think_dig = (
            {token_id(name, x, n_vocab) for x in k[name].split(",") if x} if k.get(name) else set()
            for name in ("think_stop", "think_weak", "think_dig"))
        self.stop_ids = set()
        if k.get("stop_ids"):
            self.stop_ids = {token_id("stop_ids", x, n_vocab) for x in k["stop_ids"].split(",")}
        self.cold = False
        if "cold" in k:
            if integer("cold", k["cold"]) not in (0, 1):
                raise Refused(f"cold={k['cold']}: 0 or 1 is needed")
            self.cold = int(k["cold"]) == 1
        positions = {}
        for key in ("marks", "tail", "shared"):
            if key not in k or k[key] == "":
                positions[key] = [] if key == "marks" else None
                continue
            try:
                val = [integer(key, x) for x in k[key].split(",")] if key == "marks" else [integer(key, k[key])]
            except Refused as err:
                raise Refused(f"{err}: a position of the prompt is needed") from None
            if any(p < 0 for p in val):
                raise Refused(f"{key}={k[key]}: a whole number >= 0 is needed")
            positions[key] = val if key == "marks" else val[0]
        self.marks, self.tail, self.shared = positions["marks"], positions["tail"], positions["shared"]
        room = context - CTX_SLACK - len(self.ids)
        if self.max_new > room:
            raise Refused(f"the prompt has {len(self.ids)} tokens of a {context}-token context: there is room for "
                          f"{max(room, 0)} new tokens, not {self.max_new}")

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0


# ------------------------------------------------------------------------------------------------ the engine
class Engine:
    def __init__(self, opt: Options, md: dict, out, log):
        self.opt, self.md, self.out, self.log = opt, md, out, log
        self.tokens = list(md.get("tokenizer.ggml.tokens") or [])
        self.n_vocab = len(self.tokens)
        types = md.get("tokenizer.ggml.token_type") or []
        self.offset = [SPECIAL_OFFSET if i < len(types) and types[i] in (3, 4) else 0.0 for i in range(self.n_vocab)]
        self.by_text = {}
        for i, t in enumerate(self.tokens):
            self.by_text.setdefault(t, i)
        self.ends = set(opt.eos if opt.eos is not None else end_set(md)[0])
        self.context = opt.context
        self.live: list[int] = []         # the tokens the live state has read
        self.points: list[list] = []      # restore points: [tokens, bytes, last used]
        self.clock = 0
        self.max_points = env_int("MAYA_Q4_SNAPSHOTS", 8, 0, 64, log)
        self.budget = env_int("MAYA_Q4_SNAPSHOT_MIB", self.default_mib(), 0, 1 << 30, log) << 20
        self.every = env_int("MAYA_Q4_SNAPSHOT_EVERY", 4096, 0, 1 << 30, log)
        self.token_s = env_int("MAYA_Q4_FAKE_TOKEN_MS", 1, 0, 10000, log) / 1000.0
        self.chunk_s = env_int("MAYA_Q4_FAKE_CHUNK_MS", 5, 0, 10000, log) / 1000.0
        self.echo = os.environ.get("MAYA_Q4_FAKE_ECHO", "") not in ("", "0")
        self.script_path = os.environ.get("MAYA_Q4_FAKE_SCRIPT") or None
        self.script_text, self.script_turn = None, 0
        self.record = os.environ.get("MAYA_Q4_FAKE_RECORD") or None
        # reuse off (7.2) and the kept conversations (7.3)
        self.no_reuse = env_int("MAYA_Q4_NO_REUSE", 0, 0, 1, log) == 1
        self.keep_on = env_int("MAYA_Q4_SLOT_KEEP", 0, 0, 1, log) == 1
        self.keep_cap = env_int("MAYA_Q4_SLOT_CAP", 4, 0, 64, log)
        self.keep_min = env_int("MAYA_Q4_SLOT_MIN", 1024, 1, 1 << 30, log)
        self.keep_file = os.environ.get("MAYA_Q4_SLOT_FILE") or (opt.model or "") + ".q4slots"
        self.kept: list[list[int]] = []   # the conversations set aside, the least recently used first
        self.took_back = False

    def default_mib(self) -> int:
        """What one sequence holds at the full context, in MiB (rounded up): the restore points' default budget."""
        kv = KV_TOKEN_BYTES // (2 if self.opt.kv == "q8" else 1)
        return -(-(STATE_BYTES + self.opt.context * kv) // (1 << 20))

    def point_bytes(self, n: int) -> int:
        return STATE_BYTES + n * (KV_TOKEN_BYTES // (2 if self.opt.kv == "q8" else 1))

    # ---------------------------------------------------------------- the model
    def row(self, history: list[int]) -> list[float]:
        """The next token's logits after `history`: a function of its last 4 ids and its length only."""
        h = 0xCBF29CE484222325
        for t in (len(history), *history[-4:]):
            h = ((h ^ (t & 0xFFFFFFFF)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        rnd = random.Random(h).random
        return [8.0 * rnd() - 4.0 + off for off in self.offset]

    @staticmethod
    def penalized(logits: list[float], req: Request, history: list[int]) -> list[float]:
        """logit_bias, then llama.cpp's repeat / frequency / presence penalties over the window."""
        out = list(logits)
        for t, b in req.bias.items():
            out[t] += b
        if req.last_n == 0 or (req.repeat == 1.0 and req.freq == 0.0 and req.present == 0.0):
            return out
        window = history if req.last_n == -1 or req.last_n >= len(history) else history[-req.last_n:]
        counts = {}
        for t in window:
            counts[t] = counts.get(t, 0) + 1
        for t, c in counts.items():
            x = out[t]
            x = x * req.repeat if x <= 0 else x / req.repeat
            out[t] = x - c * req.freq - req.present
        return out

    @staticmethod
    def log_softmax(logits: list[float]) -> list[float]:
        top = max(logits)
        if top == -math.inf:
            return [-math.inf] * len(logits)
        if top == math.inf:
            return [0.0 if x == math.inf else -math.inf for x in logits]
        z = top + math.log(sum(math.exp(x - top) for x in logits if x != -math.inf))
        return [x - z if x != -math.inf else -math.inf for x in logits]

    @staticmethod
    def argmax(logits: list[float]):
        best, at = -math.inf, None
        for i, x in enumerate(logits):
            if x > best:
                best, at = x, i
        return at

    def sample(self, logits: list[float], req: Request, rng: random.Random):
        """llama.cpp's chain after the penalties: top_k, top_p, min_p, temperature, the draw; None: nothing can be
        picked (every token banned)."""
        if req.greedy:
            return self.argmax(logits)
        cand = sorted(((x, i) for i, x in enumerate(logits) if x != -math.inf), key=lambda c: (-c[0], c[1]))
        if not cand:
            return None
        if 0 < req.top_k < len(cand):
            cand = cand[:req.top_k]
        if req.top_p < 1.0:
            ps = self.probs([x for x, _ in cand])
            keep, acc = len(cand), 0.0
            for k, p in enumerate(ps):
                acc += p
                if acc >= req.top_p:
                    keep = k + 1
                    break
            cand = cand[:max(1, keep)]
        if req.min_p > 0.0:
            floor = cand[0][0] + math.log(req.min_p) if req.min_p <= 1.0 else math.inf
            cand = [c for c in cand if c[0] >= floor] or cand[:1]
        ps = self.probs([x / req.temperature for x, _ in cand])
        r, acc = rng.random(), 0.0
        for (_, i), p in zip(cand, ps, strict=True):
            acc += p
            if r < acc:
                return i
        return cand[-1][1]

    @staticmethod
    def probs(xs: list[float]) -> list[float]:
        top = max(xs)
        if top == math.inf:
            ws = [1.0 if x == math.inf else 0.0 for x in xs]
        else:
            ws = [math.exp(x - top) for x in xs]
        s = sum(ws)
        return [w / s for w in ws]

    def lp_line(self, tok: int, logits: list[float], n: int) -> str:
        lps = self.log_softmax(logits)

        def fig(x):
            return NO_CHANCE if x == -math.inf else f"{x:.6f}"
        alts = sorted((i for i, x in enumerate(lps) if x != -math.inf), key=lambda i: (-lps[i], i))[:n]
        return " ".join(["LP", str(tok), fig(lps[tok])] + [f"{i}:{fig(lps[i])}" for i in alts])

    # ---------------------------------------------------------------- scripts and echo
    def scripted(self):
        """This GEN's answer from MAYA_Q4_FAKE_SCRIPT, or None (the model)."""
        if not self.script_path:
            return None
        try:
            text = Path(self.script_path).read_text(encoding="utf-8")
        except OSError:
            return None
        if text != self.script_text:
            self.script_text, self.script_turn = text, 0
        answers = json.loads(text) if text.strip() else []
        if isinstance(answers, dict):
            answers = answers.get("answers") or []
        if not answers:
            return None
        k = min(self.script_turn, len(answers) - 1)
        self.script_turn += 1
        return [int(t) for t in answers[k]]

    def echoed(self, ids: list[int], think_open: bool) -> list[int]:
        """The prompt's last user turn - its tokens after the role line, up to <|im_end|> - then <|im_end|>
        (think_end first when the prompt ends inside the reasoning)."""
        start, end, close = (self.by_text.get(t) for t in ("<|im_start|>", "<|im_end|>", "</think>"))
        body = []
        for s in reversed([k for k, t in enumerate(ids) if t == start]):
            role, k = "", s + 1
            while k < len(ids) and ids[k] != end and "Ċ" not in self.tokens[ids[k]]:
                role += self.tokens[ids[k]]
                k += 1
            if role == "user" and k < len(ids) and ids[k] != end:
                first = k + 1 if self.tokens[ids[k]] == "Ċ" else k     # (a newline merged with the text stays)
                body = ids[first:ids.index(end, k) if end in ids[k:] else len(ids)]
                break
        return ([close] if think_open and close is not None else []) + body + ([end] if end is not None else [])

    # ---------------------------------------------------------------- the cache (PROTOCOL.md 7.2)
    def restore(self, ids: list[int], warm: bool = True) -> int:
        """The longest kept state whose tokens begin `ids` and are shorter: the live one, a restore point, or a
        conversation set aside (taken back, then). warm false (cold, or MAYA_Q4_NO_REUSE): nothing is restored."""
        if not warm:
            return 0
        best, best_point = 0, None
        n = len(ids)
        if 0 < len(self.live) < n and ids[:len(self.live)] == self.live:
            best = len(self.live)
        for p in self.points:
            k = len(p[0])
            if best < k < n and ids[:k] == p[0]:
                best, best_point = k, p
        take = None
        for i, c in enumerate(self.kept):
            if best < len(c) < n and ids[:len(c)] == c:
                best, best_point, take = len(c), None, i
        if take is not None:
            c = self.kept.pop(take)
            self.took_back = True
            self.log(f"{NAME}: slots: took back a conversation of {len(c)} tokens")
        if best_point is not None:
            self.clock += 1
            best_point[2] = self.clock
        return best

    def set_aside(self) -> None:
        """The live conversation set aside (a copy), the least recently used given up over MAYA_Q4_SLOT_CAP."""
        if not self.live or any(c == self.live for c in self.kept):
            return
        self.kept.append(list(self.live))
        self.log(f"{NAME}: slots: set aside a conversation of {len(self.live)} tokens "
                 f"({self.point_bytes(len(self.live)) / (1 << 20):.1f} MiB)")
        while len(self.kept) > self.keep_cap:
            self.kept.pop(0)

    def load(self) -> None:
        """MAYA_Q4_SLOT_KEEP: the conversations written at the last QUIT (before READY, as the engine reads them)."""
        if not self.keep_on:
            return
        try:
            data = json.loads(Path(self.keep_file).read_text(encoding="utf-8"))
            convs = data.get("conversations") or []
        except (OSError, ValueError):
            return
        for c in convs:
            hist = [int(t) for t in (c.get("ids") or [])]
            if not hist:
                continue
            self.kept.append(hist)
            for p in c.get("points") or []:
                self.keep_point([int(t) for t in p])
        self.log(f"{NAME}: slots: read {len(self.kept)} conversation{'s' if len(self.kept) != 1 else ''} "
                 f"from {self.keep_file}")

    def save(self) -> None:
        """MAYA_Q4_SLOT_KEEP: the live conversation and the kept ones written at QUIT (the most recent first)."""
        if not self.keep_on:
            return
        convs = ([self.live] if self.live else []) + self.kept
        out = [{"ids": list(c), "points": [p[0] for p in self.points
                                          if len(p[0]) <= len(c) and c[:len(p[0])] == p[0]]}
               for c in convs]
        try:
            Path(self.keep_file).write_text(json.dumps({"v": 1, "conversations": out}), encoding="utf-8")
        except OSError as err:
            self.log(f"{NAME}: slots: could not write {self.keep_file} ({err})")
            return
        self.log(f"{NAME}: slots: wrote {len(out)} conversation{'s' if len(out) != 1 else ''} "
                 f"({sum(len(c) for c in convs)} tokens, "
                 f"{sum(self.point_bytes(len(c)) for c in convs) / (1 << 20):.1f} MiB) to {self.keep_file}")

    def keep_point(self, tokens: list[int]) -> None:
        if any(p[0] == tokens for p in self.points):
            return
        self.clock += 1
        self.points.append([list(tokens), self.point_bytes(len(tokens)), self.clock])

    def trim_points(self) -> None:
        self.points = [p for p in self.points if p[1] <= self.budget] if self.max_points else []
        self.points.sort(key=lambda p: p[2])
        while self.points and (len(self.points) > self.max_points or sum(p[1] for p in self.points) > self.budget):
            self.points.pop(0)

    # ---------------------------------------------------------------- one request
    def run(self, req: Request):
        """One request: its prompt read in chunks (PP), its answer (T, LP, STAT), its DONE (the record first)."""
        ids, opt = req.ids, self.opt
        written, lines = [], []
        t_start = time.monotonic()
        warm = not (self.no_reuse or req.cold)
        self.took_back = False
        reused = self.restore(ids, warm)
        if self.keep_on and self.live and (self.took_back or len(self.live) - reused >= self.keep_min):
            self.set_aside()                   # (the conversation this prompt cuts; a copy, then taken back)
        read, last = reused, len(ids) - 1
        self.live = ids[:read]
        for p in list(req.marks) + [x for x in (req.tail, req.shared) if x is not None]:  # (7.4: positions)
            if reused < p < len(ids):
                self.keep_point(ids[:p])
        prompt_ms = 0.0
        while read < len(ids) and not req.flags & ENDING:
            nxt = min(read + opt.chunk, len(ids))
            if self.every:                  # (a restore point every MAYA_Q4_SNAPSHOT_EVERY tokens, below len - 1)
                for p in range((read // self.every + 1) * self.every, min(nxt + 1, last), self.every):
                    self.keep_point(ids[:p])
            if read <= last < nxt and last > 0:
                self.keep_point(ids[:last])     # (the state before the prompt's last token: 7.2)
            if self.chunk_s:
                time.sleep(self.chunk_s)
            read = nxt
            self.live = ids[:read]
            prompt_ms = (read - reused) * 1000.0 / PROMPT_TOK_S
            tok_s = (read - reused) * 1000.0 / prompt_ms if prompt_ms else 0.0
            self.emit([f"PP {read} {len(ids)} {prompt_ms:.3f} {tok_s:.1f} {reused}"], lines)
        self.trim_points()
        finish = "cancel" if read < len(ids) else self.decode(req, written, lines)
        err = None
        if finish == "banned":
            err, finish = "every token is banned by logit_bias: nothing can be written", "cancel"
            self.log(f"qwen4moe serve: refused a request: {err}")
        if written:
            self.live = ids + written[:-1]
        decode_ms = len(written) * 1000.0 / DECODE_TOK_S
        end = ([f"ERR {err}"] if err else []) + [
            f"DONE {len(written)} {len(ids)} {prompt_ms:.3f} {decode_ms:.3f} {finish} 0 0 {reused} 0 0"]
        self.say_serve(len(ids), reused, prompt_ms, len(written), decode_ms, finish)
        lines.extend(end)
        self.write_record(req.line, req, reused, lines, finish, time.monotonic() - t_start)
        self.out(end)                       # (an ERR and its DONE in one flush: 4.9)

    def decode(self, req: Request, written: list[int], lines: list[str]) -> str:
        """The answer: `stop`, `length`, `cancel`, or `banned` when no token can be picked."""
        ids = req.ids
        rng = random.Random(req.seed if req.seed is not None else int.from_bytes(os.urandom(8), "little"))
        script = self.scripted()
        if script is None and self.echo:
            script = self.echoed(ids, ids[-1:] == [self.by_text.get("<think>")])
        thinking = req.think_end is not None
        soft_close = False                             # (a boundary written past think_soft: think_end is next, 6.4)
        # (the weak table's rule: the token before it; a resumed request's predecessor is the prompt's last)
        prev = ids[-1] if ids else None
        k = 0                                          # where in the script
        while len(written) < req.max_new:
            if req.flags & ENDING:
                return "cancel"
            history = ids + written
            logits = self.penalized(self.row(history), req, history)
            forced = thinking and ("WRAP" in req.flags or soft_close or
                                   (req.think_budget is not None and len(written) >= req.think_budget))
            if forced:
                tok = req.think_end
                if script is not None and req.think_end in script[k:]:
                    k = script.index(req.think_end, k) + 1      # (its answer goes on after its own think_end)
            else:
                tok = None
                while script is not None and k < len(script):
                    cand = script[k]
                    k += 1
                    if req.bias.get(cand, 0.0) > -100.0:
                        tok = cand
                        logits[tok] = max(logits) + 3.0
                        break
                if tok is None:
                    tok = self.sample(logits, req, rng)
                if tok is None:
                    return "banned"
            if tok == req.think_end or (req.think_also is not None and tok == req.think_also):
                thinking = False                       # (think_end_also ends the reasoning too: PROTOCOL.md 6.2)
            elif thinking and req.think_soft is not None and len(written) + 1 >= req.think_soft and (
                    tok in req.think_stop or (tok in req.think_weak and prev not in req.think_dig)):
                soft_close = True                      # (6.4: the boundary is written; think_end comes next)
            prev = tok
            out = [f"T {tok}"]
            if req.logprobs is not None:
                out.append(self.lp_line(tok, logits, req.logprobs))
            written.append(tok)
            if len(written) % 8 == 0:
                out.append(f"STAT tok_s={DECODE_TOK_S:.2f} ms_tok={1000.0 / DECODE_TOK_S:.3f}")
            self.emit(out, lines)
            if tok in self.ends or tok in req.stop_ids:
                return "stop"
            if self.token_s:
                time.sleep(self.token_s)
        return "length"

    def say_serve(self, n, reused, prompt_ms, g, decode_ms, finish):
        def rate(k, ms):
            return f"{k * 1000.0 / ms:.1f}" if ms else "0.0"
        self.log(f"qwen4moe serve: prompt {n} tokens ({reused} reused) in {prompt_ms:.1f} ms, "
                 f"{rate(n - reused, prompt_ms)} tok/s; decode {g} tokens in {decode_ms:.1f} ms, "
                 f"{rate(g, decode_ms)} tok/s; {finish}")

    def emit(self, out: list[str], lines: list[str]):
        self.out(out)
        lines.extend(out)

    def write_record(self, line: str, req: Request | None, reused: int, lines: list[str], finish: str, wall: float,
                     controls: list[str] | None = None):
        """MAYA_Q4_FAKE_RECORD: one JSON line a request, written before its DONE (a test that has the DONE has it)."""
        if not self.record:
            return
        entry = {"line": line, "max_new": getattr(req, "max_new", None), "keys": getattr(req, "keys", None),
                 "ids": getattr(req, "ids", None), "reused": reused, "out": lines, "finish": finish,
                 "controls": list(req.controls if req is not None else controls or []), "wall_s": round(wall, 4)}
        with open(self.record, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def counted_ids(line: str) -> int:
    """len(ids) of a GEN line for its DONE; 0 when they cannot be counted (PROTOCOL.md 4.9)."""
    f = line.split()
    ids = f[-1].split(",") if len(f) >= 3 else []
    return len(ids) if ids and all(x.isdigit() for x in ids) else 0


# ------------------------------------------------------------------------------------------------ the process
class Serve:
    """stdin's reader (a thread, so a control line reaches its request at once) and the request loop."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self.lock = threading.Lock()
        self.open: list[Slot] = []        # the GEN lines read whose DONE is not written yet, in order
        self.work: queue.Queue = queue.Queue()

    def control(self, word: str):
        """STOP / PAUSE [keep] / WRAP: the latest GEN read without its DONE; QUIT: every one; none open: a stray."""
        with self.lock:
            for slot in (self.open if word == "QUIT" else self.open[-1:]):
                slot.controls.append(word)
                slot.flags.add(word.split()[0])

    def reader(self):
        for raw in sys.stdin:
            s = raw.rstrip("\n").rstrip("\r").strip()
            if not s:
                continue
            head = s.split()[0]
            if head in ("GEN", "GENI"):
                slot = Slot()
                with self.lock:
                    self.open.append(slot)
                self.work.put((s, slot))
            elif head in ("STOP", "PAUSE", "WRAP"):
                self.control("PAUSE keep" if head == "PAUSE" and s.split()[-1] == "keep" else head)
            elif s == "QUIT":
                break
            else:
                self.work.put((s, None))
        self.control("QUIT")                # (QUIT or the end of stdin: as STOP for what is open, then the end)
        self.work.put((None, None))

    def loop(self):
        e = self.engine
        while True:
            line, slot = self.work.get()
            if line is None:
                return
            if slot is None:
                word = line.split()[0]
                if word in ("VLEND", "VRECLAIM"):
                    e.out([f"ERR {word}: this engine lends no memory (no external vision encoder)"])
                else:
                    e.out([f"ERR {word}: not a command this engine knows"])
                continue
            t0 = time.monotonic()
            try:
                req = Request(line, e.n_vocab, e.context, slot)
            except Refused as err:
                out = [f"ERR {err}", f"DONE 0 {counted_ids(line)} 0.0 0.0 cancel 0 0 0 0 0"]
                e.log(f"qwen4moe serve: refused a request: {err}")
                e.write_record(line, None, 0, out, "cancel", time.monotonic() - t0, slot.controls)
                e.out(out)
            else:
                e.run(req)
            with self.lock:
                self.open.remove(slot)


def write_wrapper(folder) -> str:
    """An engine exe in `folder` that runs this file with this Python: a shell script (POSIX), a .bat (Windows)."""
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    me = Path(__file__).resolve()
    if os.name == "nt":
        path = d / f"{NAME}.bat"
        path.write_text(f'@"{sys.executable}" "{me}" %*\r\n', encoding="utf-8")
    else:
        path = d / NAME
        quote = lambda s: "'" + str(s).replace("'", "'\"'\"'") + "'"   # noqa: E731
        path.write_text(f"#!/bin/sh\nexec {quote(sys.executable)} {quote(me)} \"$@\"\n", encoding="utf-8")
        path.chmod(0o755)
    return str(path)


def main(argv: list[str]) -> int:
    if argv[:1] == ["--wrapper"] and len(argv) == 2:
        print(write_wrapper(argv[1]))
        return 0
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace", newline="\n")
        except (AttributeError, ValueError):
            pass
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    if len(argv) == 1 and argv[0] in ("--version", "--help", "-h", "--licence", "--license"):  # as the engine:
        # stdout only, exit 0, no model
        if argv[0] == "--version":
            sys.stdout.write(f"{NAME} {VERSION}\n{ATTRIBUTION}\n")
        elif argv[0] in ("--licence", "--license"):
            sys.stdout.write((ROOT / "src" / "qwen4moe" / "LICENSE").read_text(encoding="utf-8"))
        else:
            sys.stdout.write(f"{NAME} (serve/qwen4moe_fake_engine.py: a stand-in that runs no model)\n\n"
                             f"usage: {NAME} --serve --model <file.gguf> [options]\n\n"
                             "  --max-context N    the positions one conversation holds\n"
                             "  --prefill-chunk N  prompt tokens per step\n"
                             "  --version, --help  print the version or this text and exit\n"
                             "  --licence, --license  print the engine's licence and exit\n"
                             f"\n{ATTRIBUTION}\n")
        sys.stdout.flush()
        return 0

    def log(s: str):
        sys.stderr.write(s + "\n")
        sys.stderr.flush()

    closed = {"done": False}

    def out(lines: list[str]):
        try:
            sys.stdout.write("".join(x + "\n" for x in lines))
            sys.stdout.flush()
        except (BrokenPipeError, ValueError, OSError):
            if not closed["done"]:
                closed["done"] = True
                log(f"{NAME}: the protocol output closed; ending")
            os._exit(1)

    threads = os.cpu_count() or 1
    log(f"{NAME}: {VERSION} (serve/qwen4moe_fake_engine.py: a stand-in that runs no model), Python "
        f"{sys.version.split()[0]}, {threads} threads")
    try:
        opt = parse_args(argv)
        try:
            md, n_tensors = read_gguf(opt.model)
        except OSError as err:
            raise StartError(f"{opt.model}: {err.strerror or err}", 1) from None
        except (ValueError, struct.error) as err:
            raise StartError(f"{opt.model}: {err}", 1) from None
        arch = str(md.get("general.architecture", ""))
        if arch != "qwen4exp":
            raise StartError(f"{opt.model} is {arch or 'no model'}, not Qwen4 (general.architecture is not qwen4exp)",
                             2)
        experts = md.get(f"{arch}.expert_count")
        if not isinstance(experts, int) or experts <= 0:
            raise StartError(f"{opt.model} is the dense Qwen4 (no experts), not Qwen4 MoE: refused", 2)
        blocks = int(md.get(f"{arch}.block_count") or 0)
        trunk = blocks - int(md.get(f"{arch}.nextn_predict_layers") or 0)
        signal = qwen4_signal(md, trunk)
        if signal is None:
            raise StartError(f"{opt.model} is Qwen3.8-Flash-Next, not Qwen4 (no Qwen4 signal: tokenizer.ggml.pre is "
                             "not \"qwen4\", the chat template has neither Qwen4's thinking-off <think></think> nor "
                             f"its <|im_start|>tool turn, and the trunk has {trunk} layers, as Qwen3.8's)", 2)
        log(f"{NAME}: {opt.model} is Qwen4, {signal}")
        if n_tensors == 0:
            raise StartError(f"{opt.model}: no tensors to load (a header without weights)", 1)
        tokens = md.get("tokenizer.ggml.tokens") or []
        if not tokens:
            raise StartError(f"{opt.model}: no vocabulary (tokenizer.ggml.tokens)", 1)
        ctx_train = int(md.get(f"{arch}.context_length") or 0)
        if opt.context is None:
            opt.context = min(CONTEXT_CAP, ctx_train or CONTEXT_CAP)
        rec = md.get(f"{arch}.attention.recurrent_layers")
        attn = sum(1 for x in rec[:trunk] if not x) if isinstance(rec, list) else 0
        log(f"{NAME}: model {opt.model}: {arch}, {trunk} layers ({trunk - attn} recurrent, {attn} attention), "
            f"{experts} experts top-{md.get(f'{arch}.expert_used_count', 0)}, vocabulary {len(tokens)}, trained "
            f"context {ctx_train}")
    except StartError as err:
        log(f"{NAME}: error: {err}")
        return err.code
    for flag, value in opt.glm:
        log(f"{NAME}: {flag} {value}: a GLM engine's flag (the Models page writes it into a config it takes for "
            "GLM's), ignored")
    for flag, value in opt.cpu_only:
        log(f"{NAME}: {flag} {value}: unused, the fake places nothing on a GPU")
    if opt.parallel > 1:
        log(f"{NAME}: WARNING - --parallel {opt.parallel}: this build runs one conversation at a time")
    if ctx_train and opt.context > ctx_train:
        log(f"{NAME}: WARNING - --max-context {opt.context} is above the trained context {ctx_train}")
    engine = Engine(opt, md, out, log)
    mib = engine.budget >> 20
    log(f"{NAME}: env MAYA_Q4_SNAPSHOTS={engine.max_points} MAYA_Q4_SNAPSHOT_MIB={mib}"
        f"{' (the default: one sequence at the full context)' if 'MAYA_Q4_SNAPSHOT_MIB' not in os.environ else ''} "
        f"MAYA_Q4_SNAPSHOT_EVERY={engine.every} (restore points); MAYA_Q4_FAKE_SCRIPT="
        f"{engine.script_path or '-'} MAYA_Q4_FAKE_ECHO={int(engine.echo)} MAYA_Q4_FAKE_RECORD={engine.record or '-'} "
        f"MAYA_Q4_FAKE_TOKEN_MS={engine.token_s * 1000:g} MAYA_Q4_FAKE_CHUNK_MS={engine.chunk_s * 1000:g}")
    log(f"{NAME}: context {opt.context}, kv {opt.kv}, restore points at most {engine.max_points} and {mib} MiB")
    log(f"{NAME}: env MAYA_Q4_NO_REUSE={int(engine.no_reuse)} "
        f"({'every prompt is read from 0: cold measurements' if engine.no_reuse else 'reuse on'})")
    if engine.keep_on:
        log(f"{NAME}: env MAYA_Q4_SLOT_KEEP=1 MAYA_Q4_SLOT_CAP={engine.keep_cap} MAYA_Q4_SLOT_MIN={engine.keep_min} "
            f"(kept conversations: at most {engine.keep_cap} besides the live one, from {engine.keep_min} tokens; "
            f"written at QUIT to {engine.keep_file})")
    else:
        log(f"{NAME}: env MAYA_Q4_SLOT_KEEP=0 (no kept conversations but a PAUSE keep's)")
    engine.load()
    ends, notes = end_set(md)
    for note in notes:
        log(f"{NAME}: WARNING - {note}")
    shown = opt.eos if opt.eos is not None else ends
    if opt.eos is not None:
        log(f"{NAME}: end ids {','.join(map(str, shown))} (--eos)")
    else:
        log(f"{NAME}: end ids " + ", ".join(f"{i} {tokens[i]}" for i in shown) +
            " (llama.cpp's end-of-generation set for this vocabulary)")
    log(f"drafting: off - the fake engine drafts nothing (--drafting {opt.drafting})")
    n_moe = trunk
    info = {"engine": VERSION, "engine_kind": "qwen4moe", "arch": arch, "context": opt.context, "kv": opt.kv,
            "experts": n_moe * experts, "expert_slots": 0, "ram_slots": n_moe * experts, "vision": "none",
            "spec": "off", "mtp": 0, "lookup": 0, "cpu_threads": opt.cpu_threads or threads,
            # (the compute backend this start runs on: src/qwen4moe/q4_serve.cpp's INFO backend=, the CPU of the real
            #  build here - the server's qwen4moeOnCpu reads it)
            "backend": "cpu", "logit_bias": 1,
            "logprobs": LOGPROBS_MAX, "think_soft": 1, "eos": ",".join(map(str, shown)) or ""}
    if opt.cvec:                       # a control vector is loaded: a request switches it with cvec=0|1
        info["cvec"] = 1
    if opt.ablate:                     # a refusal direction is loaded: ablate=1 projects it (or ablate_default)
        info["ablate"] = 1
        info["ablate_default"] = int(opt.ablate_default)
    log(f"{NAME}: session is up (serve, context {opt.context})")
    out(["INFO " + " ".join(f"{k}={v}" for k, v in info.items() if v != ""), f"READY {opt.context} stop pause"])
    serve = Serve(engine)
    threading.Thread(target=serve.reader, daemon=True).start()
    serve.loop()
    engine.save()                          # (QUIT, the end of input or a closed output: 7.3)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
