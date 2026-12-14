#!/usr/bin/env python3
"""Real requests over HTTP to maya's server with this port's engine, and what each must come back with.

The server is started from the config given (`serve/server.py --engine maya --config <file>`, as a
run-maya-<model>.sh starts it). Then, at /v1/chat/completions: three factual questions with verifiable answers, two
multi-step arithmetic questions, a code request whose answer is compiled and run against a unit test, a JSON-only
instruction, a needle in a document of at least 8K tokens, one streaming request, one streaming request cancelled
after its first pieces followed by a look at /health and another request, and a malformed request (a body that is
not JSON); an empty prompt is asked as well, which maya's server answers rather than rejects.

    python3 sycl/tests/real_queries.py --pack ~/models/glm-maya-xs/pack --engine sycl=<config>.json --out <dir> \
        [--port 8097] [--needle-tokens 8192] [--context-tokens N] [--only id,id] [--repeat N] \
        [--seconds-per-prompt-token S]

The seven verifiable checks that take seconds (the questions, the code and the JSON requests) are asked --repeat times
(default 1) in one run of the server: with the processor lane on, the model's answer to a question whose two best
tokens are close changes from one asking to the next, on maya's own engine too, and one asking of each engine decides
nothing. Transcripts are judged against each other with
    python3 sycl/tests/real_queries.py --compare <reference>/real-queries.json <sycl>/real-queries.json \
        [--pairs <reference 2>/real-queries.json <sycl 2>/real-queries.json ...]

A run passes when every verifiable answer is right, the code compiles and passes its test, the JSON parses, the needle
is found, the streamed answer arrives in pieces, the malformed request gets a 4xx status, the empty prompt an answer or
a 4xx with /health well after it, and after the cancel /health answers 200 and the next request is answered. Two
engines are judged by their transcripts (further pairs with --pairs), over every asking of each check: a check that is
not a verifiable answer must pass every time on the port; a verifiable check the reference passes every time it was
asked, the port must pass all but one of as many (one slip of the model's own is borne, none when each was asked
once); a verifiable check the reference itself slips on, the port must pass at least once less than the reference.
What the reference itself gets wrong is listed. The transcript and the verdict are in <dir>/real-queries.json, written
after every check; a request that fails or runs into its time limit is a failed check that keeps the error's text. The
exit code is 0 when it passes, 1 when it does not, 2 when the server did not come up or the needle needs more tokens
than the context has room for (the port runs a prompt token by token: 8K tokens take about half an hour). The needle
must leave room for 600 more tokens; the context is the engine's `--max-context` in its config unless --context-tokens
is given. The needle's time limit is 0.4 seconds a prompt token plus 600 by default; --seconds-per-prompt-token
changes the rate for an engine that reads a prompt slower than that.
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
MALFORMED = '{"messages": [{"role": "user", "content": "hi"'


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


def uncompiled_code(text: str, error: SyntaxError) -> dict[str, Any]:
    """The code check's result for an answer that is not Python: the interpreter's line, and the code itself."""
    return {"id": "code-compiled-and-tested", "pass": False, "returncode": None, "tail": [str(error)],
            "answer": text[:4000]}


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


def raw_call(port: int, path: str, text: str) -> tuple[int, str]:
    """One request whose body goes as given, not made into JSON: for a body that is not JSON. The status, the reply."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30.0)
    try:
        conn.request("POST", path, body=text.encode("utf-8"), headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, response.read().decode("utf-8", "replace")
    finally:
        conn.close()


def save(path: pathlib.Path, checks: list[dict[str, Any]]) -> None:
    """The transcript and the verdict as they stand: written after every check, so an ended run keeps its checks."""
    path.write_text(json.dumps({"checks": checks, "verdict": verdict(checks)}, indent=1, ensure_ascii=False),
                    encoding="utf-8")


def context_tokens(config: pathlib.Path) -> int:
    """The context the engine of `config` has room for: its `--max-context` argument; 0 when the config names none."""
    args = json.loads(config.read_text(encoding="utf-8-sig"))["args"]
    return int(args[args.index("--max-context") + 1]) if "--max-context" in args else 0


def verdict(checks: list[dict[str, Any]]) -> dict[str, Any]:
    failed = list(dict.fromkeys(c["id"] for c in checks if not c["pass"]))
    return {"pass": not failed and bool(checks), "failed": failed, "total": len(checks),
            "passed": len(checks) - len(failed)}


VERIFIABLE = ("capital-of-australia", "author-of-hamlet", "symbol-of-gold", "train-arrival", "eggs-left",
              "code-compiled-and-tested", "json-only", "needle-8k")


def tally(checks: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    """By check id, in order of first appearance: how many of its entries pass, and how many there are."""
    out: dict[str, list[int]] = {}
    for check in checks:
        count = out.setdefault(check["id"], [0, 0])
        count[0] += int(bool(check["pass"]))
        count[1] += 1
    return {check_id: (passed, total) for check_id, (passed, total) in out.items()}


def needed(reference: tuple[int, int]) -> int:
    """Of how many of its askings the port must pass a verifiable check that the reference passed `reference[0]` of
    `reference[1]`: all but one when the reference never slipped and was asked more than once (one slip of the model's
    own is borne), the one asking when it was asked once, and one less than the reference when the reference slipped."""
    right, asked = reference
    if right == asked:
        return asked - 1 if asked > 1 else 1
    return max(right - 1, 0)


def compare(reference: list[dict[str, Any]], port: list[dict[str, Any]]) -> dict[str, Any]:
    """The port's checks beside the reference's, as the pattern harness judges them, over every asking of each
    (`tally`): a verifiable check the port passes fewer times than `needed` says of the reference's count is lost;
    what the reference itself gets wrong is listed (the model misses some at this quantization, on maya's own engine
    too); every check of the port that is not a verifiable answer must pass every time, and its transcript must hold
    every verifiable one. A verifiable check the reference was never asked is not judged against it."""
    theirs, mine = tally(reference), tally(port)
    lost = [c for c in VERIFIABLE if c in theirs and c in mine and mine[c][0] < needed(theirs[c])]
    return {"pass": not lost
            and not [c for c in port if c["id"] not in VERIFIABLE and not c["pass"]]
            and not [c for c in VERIFIABLE if c not in mine],
            "lost": lost,
            "reference_fails": [c for c in VERIFIABLE if c in theirs and theirs[c][0] < theirs[c][1]],
            "port_fails": [c for c, (passed, total) in mine.items() if passed < total],
            "other_fails": [check["id"] for check in port if check["id"] not in VERIFIABLE and not check["pass"]],
            "missing": [c for c in VERIFIABLE if c not in mine],
            "counts": {c: {"reference": list(theirs[c]) if c in theirs else None,
                           "port": list(mine[c]) if c in mine else None} for c in VERIFIABLE}}


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--pack", type=pathlib.Path)
    ap.add_argument("--engine", action="append", default=[], metavar="NAME=CONFIG")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--load-seconds", type=int, default=1500)
    ap.add_argument("--needle-tokens", type=int, default=8192)
    ap.add_argument("--seconds-per-prompt-token", type=float, default=0.4,
                    help="the needle's time limit is this many seconds a prompt token plus 600 (the default leaves room over "
                         "the 0.1 seconds a token of a prompt read token by token; an engine that reads slower needs more)")
    ap.add_argument("--context-tokens", type=int, default=None,
                    help="the context the engine has room for (default: its --max-context in the config)")
    ap.add_argument("--only", default="", help="comma-separated check ids (default: all)")
    ap.add_argument("--compare", nargs=2, type=pathlib.Path, metavar=("REFERENCE", "SYCL"),
                    help="judge two transcripts against each other (the reference's, then the port's) and exit")
    ap.add_argument("--pairs", nargs="+", type=pathlib.Path, default=[], metavar="PATH",
                    help="with --compare: further transcripts, each reference's before the port's, counted with the two")
    ap.add_argument("--repeat", type=int, default=1,
                    help="how many times to ask the questions and the code and JSON requests (default: 1)")
    a = ap.parse_args()
    if a.compare:
        transcripts = [json.loads(path.read_text(encoding="utf-8"))["checks"] for path in [*a.compare, *a.pairs]]
        if len(transcripts) % 2:
            ap.error("--pairs takes an even number of transcripts, each reference's before the port's")
        reference = [check for i in range(0, len(transcripts), 2) for check in transcripts[i]]
        port = [check for i in range(1, len(transcripts), 2) for check in transcripts[i]]
        result = compare(reference, port)
        print(f"glm queries compared: {'pass' if result['pass'] else 'FAIL'} - lost from the reference: "
              f"{result['lost']}; the reference itself fails {result['reference_fails']}; the port's checks that are not "
              f"verifiable answers and fail: {result['other_fails']}; verifiable checks the port's transcript lacks: "
              f"{result['missing']}")
        for check_id, count in result["counts"].items():
            if count["port"]:
                said = [f"{where} {count[where][0]} of {count[where][1]}" for where in ("port", "reference")
                        if count[where]]
                print(f"   {check_id}: {', '.join(said)}")
        return 0 if result["pass"] else kp.FAILED_EXIT
    if a.repeat < 1:
        ap.error("--repeat is at least 1")
    if a.pack is None or a.out is None:
        ap.error("--pack and --out are needed")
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
            work = a.out / f"{name}-code"
            work.mkdir(exist_ok=True)

            def as_code(status: int, reply: Any) -> dict[str, Any]:
                if status != 200:
                    return {"id": "code-compiled-and-tested", "pass": False, "answer": str(reply)[:400]}
                try:
                    return check_code(answer_text(reply), work)
                except SyntaxError as what:
                    return uncompiled_code(answer_text(reply), what)

            for repetition in range(1, a.repeat + 1):
                if a.repeat > 1:
                    print(f"{name}: the short verifiable checks, asking {repetition} of {a.repeat}", flush=True)
                for check_id, prompt, want in FACTS:
                    run(check_id, chat_body(user(prompt), 60), short,
                        lambda status, reply, check_id=check_id, want=want: dict(
                            answer_is_alone(check_id, want, answer_text(reply)) if status == 200 else
                            {"id": check_id, "pass": False, "wanted": want, "answer": str(reply)[:400]}))
                run("code-compiled-and-tested", chat_body(user(CODE_PROMPT), 600), short, as_code)
                run("json-only", chat_body(user(JSON_PROMPT), 100), short,
                    lambda status, reply: dict(check_json(answer_text(reply)), status=status) if status == 200 else
                    {"id": "json-only", "pass": False, "answer": str(reply)[:400]})
            document, tokens = kp.needle_document(NEEDLE_SECRET, a.needle_tokens, encode)
            needle_prompt = ("Read the following inventory record and answer the question at the end.\n\n" + document +
                             "\n\nQuestion: what is the secret phrase written in the record above? "
                             "Reply with the phrase only.")
            long = float(tokens) * a.seconds_per_prompt_token + 600.0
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

            if not wanted or "empty-prompt" in wanted:
                t0 = time.monotonic()
                status, reply = ask_or_error(ask, chat_body(user(""), 20), short)
                health, _ = kp.call(a.port, "GET", "/health", timeout=120)
                result: dict[str, Any] = {"id": "empty-prompt", "status": status, "health_after": health,
                          "pass": 200 <= status < 500 and health == 200,
                          "answer": (answer_text(reply) if status == 200 else str(reply))[:300]}
                result.update(seconds=round(time.monotonic() - t0, 1), usage=(reply or {}).get("usage")
                              if isinstance(reply, dict) else None)
                record(result)
                print(f"{name} empty-prompt: {'pass' if result['pass'] else 'FAIL'} with HTTP {status}", flush=True)

            if not wanted or "malformed-body" in wanted:
                t0 = time.monotonic()
                status, reply = raw_call(a.port, "/v1/chat/completions", MALFORMED)
                result = {"id": "malformed-body", "status": status, "pass": 400 <= status < 500,
                          "answer": reply[:400], "seconds": round(time.monotonic() - t0, 1), "usage": None}
                record(result)
                print(f"{name} malformed-body: {'pass' if result['pass'] else 'FAIL'} with HTTP {status}",
                      flush=True)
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
