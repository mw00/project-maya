#!/usr/bin/env python3
"""GLM-5.3-Flash on the real pack through maya's server: a versioned set of known-answer patterns, each with a
programmatic checker, against this port's engine and against maya's HIP build, through the same server code.

known_patterns_glm.json holds GLM's set and known_patterns_ds4.json DeepSeek's (`--patterns` names the one to run):
the kinds the criterion names (arithmetic, counting, an exact format, code
that must pass its unit test, a tool call, a needle in a long context, non-English); DeepSeek's set has one kind
more, conformance: the model's prompt format end to end (a system turn, an earlier turn, a tool's result, thinking
on). A server is started from each
config given (`serve/server.py --engine maya --config <file>`, as a run-maya-<model>.sh starts it) and stopped
after its patterns. Each is asked over HTTP at /v1/chat/completions, non-streaming, greedy (temperature 0) and with
the model's thinking off (`chat_template_kwargs.enable_thinking` false; a pattern's own `chat_template_kwargs` add
to them), and its answer, with the reasoning that came beside it, goes to its checker.

    python3 sycl/tests/known_patterns.py --pack ~/models/glm-maya-xs/pack \
        --engine reference=<config of the HIP build>.json --engine sycl=<config of the port>.json --out <dir> \
        [--port 8097] [--only id,id] [--load-seconds 1500]

It passes when no pattern that passes on the reference fails on the port, and it lists the patterns the reference
itself fails. The verdict is <dir>/known-patterns.json; an engine's answers are <dir>/<its name>.json, and an engine
whose file is there is not started again. The exit code is 0 when it passes, 1 when it does not, 2 when a server did
not come up, a request failed or a pattern has no checker. The needle's document is built here from a fixed seed and
measured with the pack's tokenizer, so the tokens claimed are tokens counted (regex and jinja2, the system's Python).
"""
import argparse
import copy
import decimal
import hashlib
import http.client
import io
import json
import os
import pathlib
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import unicodedata
from typing import Any, Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sycl.tests import glm_agreement as ga  # noqa: E402
PATTERNS = pathlib.Path(__file__).with_name("known_patterns_glm.json")
ENGINE_EXIT, FAILED_EXIT = 2, 1


def call(port: int, method: str, path: str, body: dict[str, Any] | None = None,
         timeout: float | None = 30.0) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=None if body is None else json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
        reply = conn.getresponse()
        data = reply.read()
        return reply.status, (json.loads(data) if data else None)
    finally:
        conn.close()


class Server:
    """maya's server on one config, started for a `with` and stopped at its end, with its engine.

    Entering waits for /health to say "ok" (`load_seconds` at most); a server that ends before that raises
    RuntimeError with the last lines of its log.
    """

    def __init__(self, config: pathlib.Path, port: int, log: pathlib.Path, load_seconds: int):
        self.config, self.port, self.log_path, self.load_seconds = config, port, log, load_seconds
        self.p: subprocess.Popen[bytes] | None = None
        self.log: io.BufferedWriter | None = None

    def __enter__(self) -> "Server":
        self.log = open(self.log_path, "wb")
        self.p = subprocess.Popen(
            [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "maya", "--config", str(self.config),
             "--port", str(self.port)], cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + self.load_seconds
        while True:
            if self.p.poll() is not None:
                raise RuntimeError(f"the server ended with {self.p.returncode} before /health said ok: "
                                   f"{self.log_path.read_text(errors='replace')[-1500:]}")
            try:
                status, body = call(self.port, "GET", "/health", timeout=10)
                if status == 200 and (body or {}).get("status") == "ok":
                    return self
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError(f"/health did not say ok in {self.load_seconds} s: "
                                   f"{self.log_path.read_text(errors='replace')[-1500:]}")
            time.sleep(2)

    def __exit__(self, *exc: Any) -> None:
        assert self.p is not None
        os.killpg(self.p.pid, signal.SIGTERM)
        try:
            self.p.wait(120)
        except subprocess.TimeoutExpired:
            os.killpg(self.p.pid, signal.SIGKILL)
            self.p.wait(30)
        if self.log is not None:
            self.log.close()


def engine_gone(exe: pathlib.Path, seconds: int = 180) -> bool:
    """Waits until no process runs `exe` (the engine the server started lets its pinned memory go at its end)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        running = False
        for proc in pathlib.Path("/proc").iterdir():
            if proc.name.isdigit():
                try:
                    running = (proc / "exe").resolve() == exe
                except OSError:
                    continue
                if running:
                    break
        if not running:
            return True
        time.sleep(2)
    return False


ADJECTIVES = ("green", "wooden", "amber", "silent", "narrow", "hollow", "brass", "winter", "steady", "paper",
              "copper", "northern", "quiet", "rounded", "slate", "velvet")
NOUNS = ("ledger", "crate", "lantern", "bench", "drawer", "basket", "cabinet", "trolley", "stool", "frame",
         "shelf", "bundle", "hammer", "packet", "basket", "mirror")


def needle_document(secret: str, tokens: int, encode: Callable[[str], list[Any]]) -> tuple[str, int]:
    """A record of at least `tokens` tokens (by `encode`) with the secret sentence in its middle: the same words
    every time (a fixed seed). Returns the text and its tokens counted."""
    rng = random.Random(20261126)
    places = ("the store room", "the loading bay", "the back office", "the upper floor", "the west wing",
              "the workshop", "the depot", "the annex")
    moves = ("counted", "cleaned", "labelled", "sealed", "weighed", "moved", "checked", "repaired")
    entries: list[str] = []
    while True:
        for _ in range(24):
            entries.append(f"Entry {len(entries) + 1}: the {rng.choice(ADJECTIVES)} {rng.choice(NOUNS)} was "
                           f"{rng.choice(moves)} in {rng.choice(places)} before the {rng.choice(ADJECTIVES)} "
                           f"{rng.choice(NOUNS)} was put away.")
        half = len(entries) // 2
        text = (" ".join(entries[:half]) + f" Remember this: the secret phrase is '{secret}'. "
                + " ".join(entries[half:]))
        count = len(encode(text))
        if count >= tokens:
            return text, count


def request_for(pattern: dict[str, Any], defaults: dict[str, Any],
               encode: Callable[[str], list[Any]] | None = None) -> tuple[dict[str, Any], int]:
    messages = copy.deepcopy(pattern["messages"])
    tokens = 0
    if "needle" in pattern:
        assert encode is not None, "a needle needs the pack's tokenizer"
        text, tokens = needle_document(pattern["needle"]["secret"], pattern["needle"]["tokens"], encode)
        for message in messages:
            message["content"] = message["content"].replace("{document}", text)
    elif encode is not None:
        tokens = sum(len(encode(m["content"])) for m in messages if m["role"] == "user")
    body = {"messages": messages, "max_tokens": pattern.get("max_tokens", defaults["max_tokens"]),
            "temperature": defaults["temperature"], "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    if "tools" in pattern:
        body["tools"] = pattern["tools"]
    if "chat_template_kwargs" in pattern:
        body["chat_template_kwargs"] = {**body["chat_template_kwargs"], **pattern["chat_template_kwargs"]}
    return body, tokens


def folded(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in unicodedata.normalize("NFC", text).splitlines()]
    return "\n".join(line for line in lines if line)


def numbers_in(text: str) -> list[decimal.Decimal]:
    """Every number in `text` as it could be read: with its separators taken for thousands marks, and with the last
    separator taken for the decimal mark ("2.90", "2,90", "4 042"). What cannot be read is left out."""
    out: list[decimal.Decimal] = []
    for run in re.findall(r"\d[\d \u00a0.,]*\d|\d", text):
        run = run.replace("\u00a0", " ")
        plain = re.sub(r"[ .,]", "", run)
        last = max(run.rfind(","), run.rfind("."))
        tail = re.sub(r"[ .,]", "", run[:last]) + "." + run[last + 1:].replace(" ", "") if last > 0 else plain
        for candidate in {plain, tail}:
            try:
                out.append(decimal.Decimal(candidate))
            except decimal.InvalidOperation:
                continue
    return out


def check(expect: dict[str, Any], answer: dict[str, Any], workdir: pathlib.Path) -> tuple[bool, str]:
    kind = expect["type"]
    text = answer.get("text") or ""
    if kind == "number":
        value = decimal.Decimal(str(expect["value"]))
        seen = [n for n in numbers_in(text)]
        if expect.get("thinking") and not answer.get("reasoning"):
            return False, f"no reasoning came with the answer; the answer: {text[:300]!r}"
        return value in seen, f"numbers in the answer: {sorted({str(n) for n in seen})}; wanted {value}"
    if kind == "json":
        try:
            got = json.loads(text.strip())
        except ValueError:
            stripped = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip())
            fenced = None
            try:
                fenced = json.loads(stripped) == expect["value"]
            except ValueError:
                fenced = None
            return False, f"the answer is not JSON{'; without its code fences it would be right' if fenced else ''}"
        return got == expect["value"], f"JSON {'equal to' if got == expect['value'] else 'different from'} the wanted object"
    if kind == "text":
        want, have = folded(expect["value"]), folded(text)
        return want == have, f"the answer {'is' if want == have else 'differs from'} the wanted text"
    if kind == "contains":
        want = folded(expect["value"])
        if want in folded(text):
            return True, "the wanted text is in the answer"
        return False, f"the wanted text is not in the answer; the answer: {text[:300]!r}"
    if kind == "python":
        code, test = workdir / "answer.py", workdir / "test.py"
        code.write_text(text)
        test.write_text(expect["test"])
        try:
            run = subprocess.run([sys.executable, str(test), str(code)], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return False, "the unit test did not end in 120 s"
        tail = (run.stdout + run.stderr).strip().splitlines()[-3:]
        return run.returncode == 0, f"the unit test ended with {run.returncode}: {' | '.join(tail)}"
    if kind == "tool_call":
        calls = answer.get("tool_calls") or []
        if not calls:
            return False, f"no tool call; the answer: {text[:300]!r}"
        function = calls[0].get("function") or {}
        try:
            arguments = json.loads(function.get("arguments") or "")
        except ValueError:
            arguments = None
        right = function.get("name") == expect["name"] and isinstance(arguments, dict) and all(
            str(expect["arguments"][k]).casefold() in str(arguments.get(k, "")).casefold()
            for k in expect["arguments"])
        return bool(right), f"tool call {function.get('name')!r} with arguments {arguments}"
    raise KeyError(f"no checker named {kind}")


def run_engine(name: str, config: pathlib.Path, patterns: list[dict[str, Any]], defaults: dict[str, Any],
               out: pathlib.Path, ask: Callable[[dict[str, Any]], dict[str, Any]],
               encode: Callable[[str], list[Any]] | None = None, say: Callable[[str], None] = print) -> dict[str, Any]:
    results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as workdir:
        for pattern in patterns:
            body, tokens = request_for(pattern, defaults, encode)
            t0 = time.monotonic()
            reply = ask(body)
            seconds = time.monotonic() - t0
            choice = (reply.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            answer = {"text": message.get("content") or "", "tool_calls": message.get("tool_calls") or [],
                      "reasoning": message.get("reasoning_content") or ""}
            passed, detail = check(pattern["expect"], answer, pathlib.Path(workdir))
            results[pattern["id"]] = {
                "kind": pattern["kind"], "prompt_tokens": tokens, "seconds": round(seconds, 1),
                "finish_reason": choice.get("finish_reason"), "usage": reply.get("usage"),
                "text": answer["text"][:4000], "tool_calls": answer["tool_calls"],
                "reasoning_chars": len(answer["reasoning"]), "pass": passed, "detail": detail}
            say(f"{name} {pattern['id']}: {'pass' if passed else 'FAIL'} in {seconds:.0f} s ({detail})")
    return results


def verdict(results: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """From each engine's results ({pattern id: pass}): whether the port lost a pattern the reference passes, and
    which patterns the reference itself fails."""
    reference, port = results["reference"], results.get("sycl", {})
    lost = [pid for pid, r in reference.items() if r["pass"] and pid in port and not port[pid]["pass"]]
    reference_fails = [pid for pid, r in reference.items() if not r["pass"]]
    return {"pass": not lost and bool(port), "lost": lost, "reference_fails": reference_fails,
            "port_fails": [pid for pid, r in port.items() if not r["pass"]],
            "port_passed": sum(r["pass"] for r in port.values()), "port_total": len(port)}


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--pack", type=pathlib.Path, required=True, help="the model's pack directory (its tokenizer)")
    ap.add_argument("--engine", action="append", default=[], metavar="NAME=CONFIG",
                    help="an engine by the config maya's server starts it from; name the reference 'reference' and "
                         "the port 'sycl' (given in the order they run)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--patterns", type=pathlib.Path, default=PATTERNS)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--only", default="", help="comma-separated pattern ids (default: every pattern)")
    ap.add_argument("--load-seconds", type=int, default=1500, help="how long a server may take to come up")
    ap.add_argument("--ask-seconds", type=int, default=1800, help="the most one request may take")
    a = ap.parse_args()

    set_ = json.loads(a.patterns.read_text())
    defaults = set_["request"]
    wanted = [s for s in a.only.split(",") if s]
    patterns = [p for p in set_["patterns"] if not wanted or p["id"] in wanted]
    assert patterns, "no pattern selected"
    tok, _ = ga.tokenizer_and_template(a.pack)
    encode = lambda text: tok.encode(text, parse_special=True)
    a.out.mkdir(parents=True, exist_ok=True)

    engines: dict[str, pathlib.Path] = {}
    for item in a.engine:
        name, _, config = item.partition("=")
        engines[name] = pathlib.Path(config)
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for name, config in engines.items():
        own = a.out / f"{name}.json"
        if own.is_file():
            results[name] = json.loads(own.read_text())["answers"]
            print(f"{name}: {len(results[name])} answers already in {own}", flush=True)
            continue
        exe = pathlib.Path(json.loads(config.read_text())["exe"])
        with Server(config, a.port, a.out / f"{name}.server.log", a.load_seconds):
            def ask(body: dict[str, Any], port: int = a.port, limit: int = a.ask_seconds) -> dict[str, Any]:
                status, reply = call(port, "POST", "/v1/chat/completions", body,
                                     timeout=float(limit) if limit else None)
                if status != 200 or not isinstance(reply, dict) or "choices" not in reply:
                    raise RuntimeError(f"/v1/chat/completions answered {status}: {str(reply)[:800]}")
                return reply
            results[name] = run_engine(name, config, patterns, defaults, a.out, ask, encode)
        if not engine_gone(exe):
            print(f"glm patterns: {name}: the engine {exe} did not end within 180 s", file=sys.stderr)
            return ENGINE_EXIT
        own.write_text(json.dumps({"config": str(config), "answers": results[name]}, indent=1, ensure_ascii=False))

    if set(results) != set(engines) or "reference" not in results:
        print(f"glm patterns: no engine named reference among {sorted(results)}", file=sys.stderr)
        return ENGINE_EXIT
    final = verdict(results)
    report = {"patterns": {"file": str(a.patterns), "version": set_["version"], "model": set_["model"],
                           "sha256": hashlib.sha256(a.patterns.read_bytes()).hexdigest(), "count": len(patterns)},
              "engines": {name: {"config": str(engines[name]), "answers": results[name]} for name in engines},
              "verdict": final}
    (a.out / "known-patterns.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"glm patterns: {'pass' if final['pass'] else 'FAIL'} - the port passed {final['port_passed']} of "
          f"{final['port_total']}; lost from the reference: {final['lost']}; the reference itself fails "
          f"{final['reference_fails']}")
    return 0 if final["pass"] else FAILED_EXIT


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, AssertionError, KeyError, FileNotFoundError, ValueError) as what:
        print(f"glm patterns: {what}", file=sys.stderr)
        sys.exit(ENGINE_EXIT)
