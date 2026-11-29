"""sycl/tests/real_queries.py's parts that need no server: the request body, the reading of a streamed answer, and
every check (the code check against a right and a wrong answer).

    python3 -m unittest sycl.tests.real_queries_test
"""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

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


class CommandLine(unittest.TestCase):
    def test_the_documented_command_starts(self):
        """`python3 sycl/tests/real_queries.py --help` names the options: started as a script, the harness must find the
        two siblings it imports, which live in the worktree's sycl/tests and not on a script's own import path."""
        done = subprocess.run([sys.executable, rq.__file__, "--help"], capture_output=True, text=True)
        self.assertEqual((done.returncode, "--pack" in done.stdout), (0, True), done.stderr)


if __name__ == "__main__":
    unittest.main()
