"""sycl/tests/real_queries.py's parts that need no server: the request body, the reading of a streamed answer, and
every check (the code check against a right and a wrong answer).

    python3 -m unittest sycl.tests.real_queries_test
"""
import http.server
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest
from typing import Any

from sycl.tests import real_queries as rq

RAW = (b": keep-alive\n\n"
       b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
       b'data: {"choices":[{"delta":{"content":"A riv"}}]}\n\n'
       b'data: {"choices":[{"delta":{"content":"er cuts"}}]}\n\n'
       b'data: {"choices":[{"delta":{"content":"."},"finish_reason":"stop"}]}\n\n'
       b"data: [DONE]\n\n")
GOOD = ("def fizzbuzz(n):\n"
        "    out = []\n"
        "    for i in range(1, n + 1):\n"
        "        word = ''\n"
        "        if i % 3 == 0:\n"
        "            word += 'Fizz'\n"
        "        if i % 5 == 0:\n"
        "            word += 'Buzz'\n"
        "        out.append(word or str(i))\n"
        "    return out\n")


class Stream(unittest.TestCase):
    def test_the_events_of_a_streamed_body_without_the_end_marker(self):
        events = rq.sse_events(RAW)
        self.assertEqual(len(events), 4)
        self.assertEqual(rq.stream_pieces(events), ["A riv", "er cuts", "."])

    def test_a_line_that_is_not_json_is_skipped_and_an_empty_body_has_nothing(self):
        self.assertEqual(rq.sse_events(b'data: not json\n\ndata: {"x": 1}\n\n'), [{"x": 1}])
        self.assertEqual(rq.sse_events(b""), [])

    def test_the_request_is_greedy_without_thinking(self):
        body = rq.chat_body([{"role": "user", "content": "hi"}], 60, stream=True)
        self.assertEqual((body["stream"], body["temperature"], body["max_tokens"], body["chat_template_kwargs"]),
                         (True, 0, 60, {"enable_thinking": False}))
        self.assertFalse(rq.chat_body([], 5)["stream"])


class Checks(unittest.TestCase):
    def test_an_answer_is_right_when_it_is_the_answer_alone(self):
        for text in ("Canberra", "**Canberra**", " Canberra. ", "canberra\n"):
            self.assertTrue(rq.answer_is_alone("capital-of-australia", "Canberra", text)["pass"], text)
        for text in ("The capital of Australia is Canberra.", "Sydney", ""):
            self.assertFalse(rq.answer_is_alone("capital-of-australia", "Canberra", text)["pass"], text)
        self.assertTrue(rq.answer_is_alone("train-arrival", "13:05", "13:05")["pass"])
        self.assertFalse(rq.answer_is_alone("train-arrival", "13:05", "13:05 (1:05 pm)")["pass"])
        self.assertTrue(rq.answer_is_alone("author-of-hamlet", "Shakespeare", "William Shakespeare")["pass"])
        self.assertFalse(rq.answer_is_alone("author-of-hamlet", "Shakespeare", "Francis Bacon")["pass"])
        self.assertFalse(rq.answer_is_alone("author-of-hamlet", "Shakespeare",
                                           "The play Hamlet was written by William Shakespeare.")["pass"])
        self.assertEqual(len(rq.FACTS), 5)

    def test_the_code_check_compiles_and_runs_the_unit_test(self):
        with tempfile.TemporaryDirectory() as d:
            passed = rq.check_code("```python\n" + GOOD + "```", pathlib.Path(d))
            self.assertTrue(passed["pass"], passed)
            self.assertFalse(rq.check_code(GOOD.replace("n + 1", "n"), pathlib.Path(d))["pass"])
            with self.assertRaises(SyntaxError):
                rq.check_code("def fizzbuzz(n:", pathlib.Path(d))

    def test_json_only(self):
        self.assertTrue(rq.check_json("[2, 3, 5, 7, 11]")["pass"])
        self.assertTrue(rq.check_json(" [2, 3, 5, 7, 11]\n")["pass"])
        self.assertFalse(rq.check_json("```json\n[2, 3, 5, 7, 11]\n```")["pass"])
        self.assertFalse(rq.check_json("[2, 3, 5, 7]")["pass"])
        self.assertFalse(rq.check_json("Here are the primes: 2, 3, 5, 7, 11")["pass"])

    def test_verdict(self):
        self.assertTrue(rq.verdict([{"id": "a", "pass": True}])["pass"])
        v = rq.verdict([{"id": "a", "pass": True}, {"id": "b", "pass": False}])
        self.assertEqual((v["pass"], v["failed"], v["passed"], v["total"]), (False, ["b"], 1, 2))
        self.assertFalse(rq.verdict([])["pass"])

    def test_a_request_that_fails_or_runs_into_its_limit_is_a_failed_answer_with_the_error(self):
        def answers(body, limit):
            return 200, {"choices": [{"message": {"content": "Canberra"}}]}

        def times_out(body, limit):
            raise TimeoutError("timed out")

        self.assertEqual(rq.ask_or_error(answers, {}, 1)[0], 200)
        self.assertEqual(rq.ask_or_error(times_out, {}, 1), (0, "TimeoutError: timed out"))

    def test_the_transcript_holds_the_checks_so_far_and_their_verdict(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "real-queries.json"
            rq.save(path, [{"id": "a", "pass": True}])
            first = json.loads(path.read_text())
            rq.save(path, [{"id": "a", "pass": True}, {"id": "needle-8k", "pass": False}])
            second = json.loads(path.read_text())
        self.assertEqual((first["verdict"]["pass"], len(second["checks"]), second["verdict"]["failed"]),
                         (True, 2, ["needle-8k"]))

    def test_the_context_is_read_from_the_engine_config(self):
        """The needle's fit check takes the engine's context from the config: with a fixed default of 8192 the documented
        command line refused its own default needle (8192 tokens and 600 more of room), found by the first real run."""
        with tempfile.TemporaryDirectory() as d:
            with_context = pathlib.Path(d) / "a.json"
            with_context.write_text(json.dumps({"exe": "maya", "args": ["--glm-pack", "p", "--max-context", "32768"]}))
            without = pathlib.Path(d) / "b.json"
            without.write_text(json.dumps({"exe": "maya", "args": ["--glm-pack", "p"]}))
            self.assertEqual((rq.context_tokens(with_context), rq.context_tokens(without)), (32768, 0))


class Compare(unittest.TestCase):
    OTHERS = ("streamed-in-pieces", "cancelled-then-healthy", "empty-prompt", "malformed-body")

    def transcript(self, failed: frozenset[str] | set[str] = frozenset()) -> list[dict[str, Any]]:
        return [{"id": cid, "pass": cid not in failed} for cid in rq.VERIFIABLE + self.OTHERS]

    def test_a_slip_the_reference_makes_too_is_listed_and_costs_the_port_nothing(self):
        result = rq.compare(self.transcript({"train-arrival"}), self.transcript({"train-arrival"}))
        self.assertEqual((result["pass"], result["lost"], result["reference_fails"], result["port_fails"]),
                         (True, [], ["train-arrival"], ["train-arrival"]))

    def test_an_answer_the_reference_gets_right_is_lost_when_the_port_does_not_get_it(self):
        result = rq.compare(self.transcript(), self.transcript({"train-arrival"}))
        self.assertEqual((result["pass"], result["lost"], result["reference_fails"]), (False, ["train-arrival"], []))

    def test_the_port_s_other_checks_must_pass_and_its_transcript_must_hold_every_answer(self):
        stream = rq.compare(self.transcript(), self.transcript({"streamed-in-pieces"}))
        missing = rq.compare(self.transcript(), [c for c in self.transcript() if c["id"] != "needle-8k"])
        self.assertEqual((stream["pass"], stream["other_fails"]), (False, ["streamed-in-pieces"]))
        self.assertEqual((missing["pass"], missing["missing"]), (False, ["needle-8k"]))
        same = rq.compare(self.transcript(), self.transcript())
        self.assertEqual({k: v for k, v in same.items() if k != "counts"},
                         {"pass": True, "lost": [], "reference_fails": [], "port_fails": [], "other_fails": [],
                          "missing": []})
        self.assertEqual(same["counts"]["eggs-left"], {"reference": [1, 1], "port": [1, 1]})

    def fives(self, failed: dict[str, int]) -> list[dict[str, Any]]:
        return [{**c, "pass": c["id"] not in failed or repetition >= failed[c["id"]]}
                for repetition in range(5) for c in self.transcript()]

    def test_how_many_askings_the_port_must_pass(self):
        self.assertEqual([rq.needed(count) for count in ((1, 1), (0, 1), (5, 5), (4, 5), (1, 5), (0, 5))],
                         [1, 0, 4, 3, 0, 0])

    def test_over_five_askings_one_slip_is_borne_where_the_reference_never_slips(self):
        one = rq.compare(self.fives({}), self.fives({"eggs-left": 1}))
        two = rq.compare(self.fives({}), self.fives({"eggs-left": 2}))
        self.assertEqual((one["pass"], one["lost"], one["port_fails"], one["counts"]["eggs-left"]),
                         (True, [], ["eggs-left"], {"reference": [5, 5], "port": [4, 5]}))
        self.assertEqual((two["pass"], two["lost"]), (False, ["eggs-left"]))

    def test_where_the_reference_slips_itself_the_port_must_pass_once_less_at_least(self):
        same = rq.compare(self.fives({"train-arrival": 2}), self.fives({"train-arrival": 3}))
        fewer = rq.compare(self.fives({"train-arrival": 2}), self.fives({"train-arrival": 4}))
        self.assertEqual((same["pass"], same["reference_fails"], same["counts"]["train-arrival"]),
                         (True, ["train-arrival"], {"reference": [3, 5], "port": [2, 5]}))
        self.assertEqual((fewer["pass"], fewer["lost"]), (False, ["train-arrival"]))


class UncompiledCode(unittest.TestCase):
    def test_the_code_that_does_not_compile_is_kept_with_the_interpreter_s_line(self):
        with self.assertRaises(SyntaxError) as raised:
            compile("def add(a, b)\n    return a + b\n", "answer.py", "exec")
        result = rq.uncompiled_code("def add(a, b)\n    return a + b\n", raised.exception)
        self.assertEqual((result["id"], result["pass"], result["returncode"], result["answer"]),
                         ("code-compiled-and-tested", False, None, "def add(a, b)\n    return a + b\n"))
        self.assertIn("answer.py", result["tail"][0])


class RawCall(unittest.TestCase):
    def test_a_body_that_is_not_json_goes_as_given_and_the_status_comes_back(self):
        self.assertRaises(ValueError, json.loads, rq.MALFORMED)
        received = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": {"message": "Expecting a delimiter"}}')

            def log_message(self, format: str, *args: object) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            status, reply = rq.raw_call(server.server_port, "/v1/chat/completions", rq.MALFORMED)
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual((status, reply, received),
                         (400, '{"error": {"message": "Expecting a delimiter"}}', [rq.MALFORMED.encode()]))


class CommandLine(unittest.TestCase):
    def test_the_documented_command_starts(self):
        """`python3 sycl/tests/real_queries.py --help` names the options: started as a script, the harness must find the
        two siblings it imports, which live in the worktree's sycl/tests and not on a script's own import path."""
        done = subprocess.run([sys.executable, rq.__file__, "--help"], capture_output=True, text=True)
        self.assertEqual((done.returncode, "--pack" in done.stdout), (0, True), done.stderr)


    def test_two_transcripts_are_judged_against_each_other(self):
        ids = rq.VERIFIABLE + Compare.OTHERS
        right = [{"id": cid, "pass": True} for cid in ids]
        with tempfile.TemporaryDirectory() as d:
            reference, port = pathlib.Path(d) / "r.json", pathlib.Path(d) / "s.json"
            reference.write_text(json.dumps({"checks": right, "verdict": {}}))
            port.write_text(json.dumps({"checks": [{**c, "pass": False} if c["id"] == "needle-8k" else c
                                                for c in right], "verdict": {}}))
            script = [sys.executable, str(pathlib.Path(rq.__file__)), "--compare"]
            lost = subprocess.run([*script, str(reference), str(port)], capture_output=True, text=True, timeout=60)
            same = subprocess.run([*script, str(reference), str(reference)], capture_output=True, text=True, timeout=60)
        self.assertEqual((lost.returncode, same.returncode), (1, 0))

    def test_further_pairs_of_transcripts_are_counted_with_the_two(self):
        right = [{"id": cid, "pass": True} for cid in rq.VERIFIABLE + Compare.OTHERS]
        no_needle = [{**c, "pass": False} if c["id"] == "needle-8k" else c for c in right]
        with tempfile.TemporaryDirectory() as d:
            paths = [pathlib.Path(d) / f"{n}.json" for n in "abcd"]
            for path, checks in zip(paths, (right, no_needle, right, right)):
                path.write_text(json.dumps({"checks": checks, "verdict": {}}))
            script = [sys.executable, str(pathlib.Path(rq.__file__)), "--compare", str(paths[0]), str(paths[1])]
            pairs = subprocess.run([*script, "--pairs", str(paths[2]), str(paths[3])], capture_output=True,
                                   text=True, timeout=60)
            odd = subprocess.run([*script, "--pairs", str(paths[2])], capture_output=True, text=True, timeout=60)
        self.assertEqual((pairs.returncode, odd.returncode), (0, 2))
        self.assertIn("needle-8k: port 1 of 2, reference 2 of 2", pairs.stdout)


if __name__ == "__main__":
    unittest.main()
