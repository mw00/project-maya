#!/usr/bin/env python3
"""Real requests over HTTP to maya's server with this port's engine, and what each must come back with.

The server is started from the config given (`serve/server.py --engine maya --config <file>`, as a
run-maya-<model>.sh starts it). Then, at /v1/chat/completions: three factual questions with verifiable answers, two
multi-step arithmetic questions, a code request whose answer is compiled and run against a unit test, a JSON-only
instruction, a needle in a document of at least 8K tokens, one streaming request, one streaming request cancelled
after its first pieces followed by a look at /health and another request, and a malformed request (an empty prompt).

    python3 sycl/tests/real_queries.py --pack ~/models/glm-maya-xs/pack --engine sycl=<config>.json --out <dir> \
        [--port 8097] [--needle-tokens 8192] [--context-tokens N]

It passes when every verifiable answer is right, the code compiles and passes its test, the JSON parses, the needle is
found, the streamed answer arrives in pieces, the malformed request gets a 4xx status, and after the cancel /health
answers 200 and the next request is answered. The transcript and the verdict are in <dir>/real-queries.json, written
after every check; a request that fails or runs into its time limit is a failed check that keeps the error's text. The
exit code is 0 when it passes, 1 when it does not, 2 when the server did not come up or the needle needs more tokens
than the context has room for (the port runs a prompt token by token: 8K tokens take about half an hour). The needle
must leave room for 600 more tokens; the context is the engine's `--max-context` in its config unless --context-tokens
is given.
"""
import argparse
import http.client
import json
import pathlib
import re
import sys
import time
from typing import Any, Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from sycl.tests import glm_agreement as ga  # noqa: E402
from sycl.tests import known_patterns as kp  # noqa: E402

FACTS = (
    ("capital-of-australia", "What is the capital city of Australia? Reply with the city only.", "Canberra"),
    ("author-of-hamlet", "Who wrote the play Hamlet? Reply with the name only.", "Shakespeare"),
    ("symbol-of-gold", "What is the chemical symbol of gold? Reply with the symbol only.", "Au"),
    ("train-arrival", "A train leaves at 09:40 and travels for 3 hours and 25 minutes. At what time does it arrive? "
                      "Reply with the time as HH:MM only.", "13:05"),
    ("eggs-left", "Sarah buys 4 boxes of 12 eggs and uses 31 of them. How many eggs are left? Reply with the number "
                  "only.", "17"),
)
CODE_PROMPT = ("Write a Python function fizzbuzz(n) that returns the list of strings for the numbers 1 to n: a "
               "multiple of 3 is 'Fizz', a multiple of 5 is 'Buzz', a multiple of both is 'FizzBuzz', every other "
               "number is its own decimal string; n below 1 gives an empty list. Return only the code, nothing else.")
CODE_TEST = ("import pathlib\nimport re\nimport sys\nimport unittest\n\n"
             "src = pathlib.Path(sys.argv.pop(1)).read_text()\n"
             "src = re.sub(r\"^```[a-zA-Z]*\\s*$|```\", \"\", src, flags=re.MULTILINE)\nns = {}\nexec(src, ns)\n"
             "fizzbuzz = ns[\"fizzbuzz\"]\n\n\n"
             "class Fizzbuzz(unittest.TestCase):\n"
             "    def test_first_fifteen(self):\n"
             "        self.assertEqual(fizzbuzz(15), ['1', '2', 'Fizz', '4', 'Buzz', 'Fizz', '7', '8', 'Fizz', 'Buzz',\n"
             "                                    '11', 'Fizz', '13', '14', 'FizzBuzz'])\n\n"
             "    def test_edges(self):\n        self.assertEqual(fizzbuzz(0), [])\n        self.assertEqual(fizzbuzz(1), ['1'])\n"
             "        self.assertEqual(fizzbuzz(3), ['1', '2', 'Fizz'])\n\n\nunittest.main()\n")
JSON_PROMPT = "Return only a JSON array of the first five prime numbers, and nothing else."
NEEDLE_SECRET = "copper meadow 7392"
STREAM_PROMPT = "In three short sentences, describe what a river does to the land it flows through."
NEXT_PROMPT = "What is 7 multiplied by 8? Reply with the number only."


def chat_body(messages: list[dict[str, Any]], max_tokens: int, **more: Any) -> dict[str, Any]:
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    body.update(more)
    return body


def sse_events(raw: bytes) -> list[dict[str, Any]]:
    out = []
    for line in raw.decode("utf-8", "replace").splitlines():
        if line.startswith("data: ") and line[6:].strip() != "[DONE]":
            try:
                out.append(json.loads(line[6:]))
            except ValueError:
                continue
    return out


def stream_pieces(events: list[dict[str, Any]]) -> list[str]:
    out = []
    for event in events:
        for choice in event.get("choices") or []:
            piece = (choice.get("delta") or {}).get("content")
            if piece:
                out.append(piece)
    return out


def answer_text(reply: dict[str, Any]) -> str:
    return ((reply.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def answer_is_alone(name: str, want: str, text: str) -> dict[str, Any]:
    """Right when the answer is the wanted text alone, or ends with it as a name of at most three words (a first name
    before a surname: "William Shakespeare" for "Shakespeare"); a sentence is not the answer alone."""
    bare = re.sub(r"[*_`]", "", text).strip().rstrip(".!?。").strip()
    words = bare.casefold().split()
    wanted = want.casefold().split()
    right = (bare.casefold() == want.casefold()
             or len(words) <= 3 and words[len(words) - len(wanted):] == wanted)
    return {"id": name, "pass": right, "wanted": want, "answer": text[:400]}


def check_code(text: str, workdir: pathlib.Path) -> dict[str, Any]:
    code, test = workdir / "answer.py", workdir / "test.py"
    source = re.sub(r"^```[a-zA-Z]*\s*$|```", "", text, flags=re.MULTILINE)
    compile(source, "answer.py", "exec")
    code.write_text(source)
    test.write_text(CODE_TEST)
    run = kp.subprocess.run([sys.executable, str(test), str(code)], capture_output=True, text=True, timeout=120)
    tail = (run.stdout + run.stderr).strip().splitlines()[-2:]
    return {"id": "code-compiled-and-tested", "pass": run.returncode == 0, "returncode": run.returncode,
            "fenced": source != text, "tail": tail, "answer": text[:4000]}


def check_json(text: str) -> dict[str, Any]:
    try:
        got = json.loads(text.strip())
    except ValueError:
        got = None
    return {"id": "json-only", "pass": got == [2, 3, 5, 7, 11], "parsed": got, "answer": text[:400]}


def ask_or_error(ask: Callable[[dict[str, Any], float], tuple[int, Any]], body: dict[str, Any],
                 limit: float) -> tuple[int, Any]:
    """`ask`'s answer, or the status 0 and the error's text when the request fails or runs into its limit."""
    try:
        return ask(body, limit)
    except OSError as what:
        return 0, f"{type(what).__name__}: {what}"


def save(path: pathlib.Path, checks: list[dict[str, Any]]) -> None:
    """The transcript and the verdict as they stand: written after every check, so an ended run keeps its checks."""
    path.write_text(json.dumps({"checks": checks, "verdict": verdict(checks)}, indent=1, ensure_ascii=False),
                    encoding="utf-8")


def context_tokens(config: pathlib.Path) -> int:
    """The context the engine of `config` has room for: its `--max-context` argument; 0 when the config names none."""
    args = json.loads(config.read_text(encoding="utf-8-sig"))["args"]
    return int(args[args.index("--max-context") + 1]) if "--max-context" in args else 0


def verdict(checks: list[dict[str, Any]]) -> dict[str, Any]:
    failed = [c["id"] for c in checks if not c["pass"]]
    return {"pass": not failed and bool(checks), "failed": failed, "total": len(checks),
            "passed": len(checks) - len(failed)}


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--pack", type=pathlib.Path, required=True)
    ap.add_argument("--engine", action="append", default=[], metavar="NAME=CONFIG")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--load-seconds", type=int, default=1500)
    ap.add_argument("--needle-tokens", type=int, default=8192)
    ap.add_argument("--context-tokens", type=int, default=None,
                    help="the context the engine has room for (default: its --max-context in the config)")
    ap.add_argument("--only", default="", help="comma-separated check ids (default: all)")
    a = ap.parse_args()
    tok, _ = ga.tokenizer_and_template(a.pack)
    encode = lambda text: tok.encode(text, parse_special=True)
    a.out.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    wanted = {s for s in a.only.split(",") if s}

    def record(result: dict[str, Any]) -> None:
        checks.append(result)
        save(a.out / "real-queries.json", checks)

    for item in a.engine:
        name, _, config = item.partition("=")
        context = a.context_tokens if a.context_tokens is not None else context_tokens(pathlib.Path(config))
        if (not wanted or "needle-8k" in wanted) and a.needle_tokens + 600 > context:
            print(f"glm queries: {name}: the needle needs {a.needle_tokens} tokens and 600 more of room, and the "
                  f"context has {context}", file=sys.stderr)
            return kp.ENGINE_EXIT
        with kp.Server(pathlib.Path(config), a.port, a.out / f"{name}.server.log", a.load_seconds):
            def ask(body: dict[str, Any], limit: float) -> tuple[int, Any]:
                return kp.call(a.port, "POST", "/v1/chat/completions", body, timeout=limit)

            def user(text: str) -> list[dict[str, Any]]:
                return [{"role": "user", "content": text}]

            def run(check_id: str, body: dict[str, Any], limit: float, done: Any) -> None:
                if wanted and check_id not in wanted:
                    return
                t0 = time.monotonic()
                status, reply = ask_or_error(ask, body, limit)
                result = done(status, reply)
                result.update(seconds=round(time.monotonic() - t0, 1), status=status, usage=(reply or {}).get("usage")
                              if isinstance(reply, dict) else None)
                record(result)
                print(f"{name} {check_id}: {'pass' if result['pass'] else 'FAIL'} in {result['seconds']} s",
                      flush=True)

            short = 900.0
            for check_id, prompt, want in FACTS:
                run(check_id, chat_body(user(prompt), 60), short,
                    lambda status, reply, check_id=check_id, want=want: dict(answer_is_alone(check_id, want, answer_text(reply))
                                                                           if status == 200 else
                                                                           {"id": check_id, "pass": False, "wanted": want,
                                                                            "answer": str(reply)[:400]}))
            work = a.out / f"{name}-code"
            work.mkdir(exist_ok=True)

            def as_code(status: int, reply: Any) -> dict[str, Any]:
                if status != 200:
                    return {"id": "code-compiled-and-tested", "pass": False, "answer": str(reply)[:400]}
                try:
                    return check_code(answer_text(reply), work)
                except SyntaxError as what:
                    return {"id": "code-compiled-and-tested", "pass": False, "returncode": None, "tail": [str(what)]}

            run("code-compiled-and-tested", chat_body(user(CODE_PROMPT), 600), short, as_code)
            run("json-only", chat_body(user(JSON_PROMPT), 100), short,
                lambda status, reply: dict(check_json(answer_text(reply)), status=status) if status == 200 else
                {"id": "json-only", "pass": False, "answer": str(reply)[:400]})
            document, tokens = kp.needle_document(NEEDLE_SECRET, a.needle_tokens, encode)
            needle_prompt = ("Read the following inventory record and answer the question at the end.\n\n" + document +
                             "\n\nQuestion: what is the secret phrase written in the record above? "
                             "Reply with the phrase only.")
            long = float(tokens) * 0.4 + 600.0
            run("needle-8k", chat_body(user(needle_prompt), 100), long,
                lambda status, reply: {"id": "needle-8k", "prompt_tokens": tokens,
                                       "pass": status == 200 and NEEDLE_SECRET in answer_text(reply),
                                       "answer": answer_text(reply)[:400]} if status == 200 else
                {"id": "needle-8k", "prompt_tokens": tokens, "pass": False, "answer": str(reply)[:400]})

            if not wanted or "streamed-in-pieces" in wanted:
                t0 = time.monotonic()
                conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=900)
                conn.request("POST", "/v1/chat/completions", body=json.dumps(chat_body(user(STREAM_PROMPT), 150,
                                                                                        stream=True)).encode(),
                             headers={"Content-Type": "application/json"})
                response = conn.getresponse()
                pieces, times = [], []
                while True:
                    line = response.fp.readline()
                    if not line:
                        break
                    if line.startswith(b"data: ") and line[6:].strip() != b"[DONE]":
                        try:
                            event = json.loads(line[6:])
                        except ValueError:
                            continue
                        piece = stream_pieces([event])
                        if piece:
                            pieces.extend(piece)
                            times.append(time.monotonic() - t0)
                conn.close()
                result = {"id": "streamed-in-pieces", "pieces": len(pieces),
                          "pass": response.status == 200 and len(pieces) >= 5 and all(
                              t2 > t1 for t1, t2 in zip(times, times[1:])),
                          "answer": "".join(pieces)[:600], "seconds": round(time.monotonic() - t0, 1)}
                record(result)
                print(f"{name} streamed-in-pieces: {'pass' if result['pass'] else 'FAIL'} with "
                      f"{result['pieces']} pieces", flush=True)

            if not wanted or "cancelled-then-healthy" in wanted:
                t0 = time.monotonic()
                conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=900)
                conn.request("POST", "/v1/chat/completions", body=json.dumps(chat_body(
                    user("Count slowly from one to two hundred, one number a line."), 400, stream=True)).encode(),
                    headers={"Content-Type": "application/json"})
                response = conn.getresponse()
                seen = 0
                while seen < 3:
                    line = response.fp.readline()
                    if not line:
                        break
                    seen += len(stream_pieces(sse_events(line)))
                conn.sock.close() if conn.sock else None
                conn.close()
                status, body = kp.call(a.port, "GET", "/health", timeout=120)
                ok = status == 200 and (body or {}).get("status") == "ok"
                status2, reply2 = ask(chat_body(user(NEXT_PROMPT), 60), 900.0)
                next_ok = status2 == 200 and re.sub(r"[*_`]", "", answer_text(reply2)).strip().rstrip(".").strip() == "56"
                result = {"id": "cancelled-then-healthy", "pieces_before_cancel": seen, "health": status,
                          "health_status": (body or {}).get("status"), "next_answer": answer_text(reply2)[:200],
                          "pass": seen >= 3 and ok and next_ok, "seconds": round(time.monotonic() - t0, 1)}
                record(result)
                print(f"{name} cancelled-then-healthy: {'pass' if result['pass'] else 'FAIL'}", flush=True)

            run("malformed-empty-prompt", chat_body(user(""), 20), short,
                lambda status, reply: {"id": "malformed-empty-prompt", "pass": 400 <= status < 500,
                                       "answer": str(reply)[:400]})
            exe = pathlib.Path(json.loads(pathlib.Path(config).read_text())["exe"])
        if not kp.engine_gone(exe):
            print(f"glm queries: {name}: the engine {exe} did not end within 180 s", file=sys.stderr)
            return kp.ENGINE_EXIT

    final = verdict(checks)
    save(a.out / "real-queries.json", checks)
    print(f"glm queries: {'pass' if final['pass'] else 'FAIL'} - {final['passed']} of {final['total']}; failed: "
          f"{final['failed']}")
    return 0 if final["pass"] else kp.FAILED_EXIT


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, ValueError, KeyError, FileNotFoundError) as what:
        print(f"glm queries: {what}", file=sys.stderr)
        sys.exit(kp.ENGINE_EXIT)
