"""sycl/tests/known_patterns.py's parts that need no server: the number reader, every checker, the needle document,
the request for a pattern, the verdict, and one engine's whole run against a stand-in `ask` that answers from the
patterns file's own expectations. Both sets are checked too, the GLM one and the DeepSeek one: ids unique, the seven
kinds present (the DeepSeek one has conformance beside them), every checker one the runner knows.

    python3 -m unittest sycl.tests.known_patterns_test
"""
import decimal
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any

from sycl.tests import known_patterns as kp

HERE = pathlib.Path(__file__).parent
SETS = {name: json.loads((HERE / f"known_patterns_{name}.json").read_text()) for name in ("glm", "ds4")}
SET = SETS["glm"]
BY_ID = {p["id"]: p for p in SET["patterns"]}
KINDS = {"arithmetic", "counting", "format", "code", "tool_call", "needle", "non_english"}
CONFORMANCE = "conformance"          # DeepSeek's set alone: the model's prompt format end to end
CONFORMANCE_IDS = ["conformance-system-role", "conformance-earlier-turn", "conformance-tool-result",
                   "conformance-thinking"]

IS_BALANCED = ("def is_balanced(s):\n"
               "    pairs = {')': '(', ']': '[', '}': '{'}\n"
               "    stack = []\n"
               "    for c in s:\n"
               "        if c in '([{':\n"
               "            stack.append(c)\n"
               "        elif c in pairs:\n"
               "            if not stack or stack.pop() != pairs[c]:\n"
               "                return False\n"
               "    return not stack\n")
TOP3 = ("def top3(text):\n"
        "    counts = {}\n"
        "    for word in text.lower().split():\n"
        "        counts[word] = counts.get(word, 0) + 1\n"
        "    ranked = sorted(counts, key=lambda w: (-counts[w], w))\n"
        "    return ranked[:3]\n")


SECOND_LARGEST = ("def second_largest(nums):\n"
                  "    values = sorted(set(nums), reverse=True)\n"
                  "    return values[1] if len(values) > 1 else None\n")
FIZZBUZZ = ("def fizzbuzz(n):\n"
            "    return [\"FizzBuzz\" if i % 15 == 0 else \"Fizz\" if i % 3 == 0 else \"Buzz\" if i % 5 == 0 else str(i)\n"
            "            for i in range(1, n + 1)]\n")


def words(text: str) -> list[str]:
    return text.split()


def right_answer(pattern: dict[str, Any]) -> dict[str, Any]:
    kind, want = pattern["expect"]["type"], pattern["expect"]
    if kind == "number":
        thought = {"reasoning": "The thought that led to it."} if want.get("thinking") else {}
        return {"text": f"The answer is {want['value']}.", **thought}
    if kind == "json":
        return {"text": json.dumps(want["value"])}
    if kind in ("text", "contains"):
        return {"text": want["value"]}
    if kind == "python":
        asked = pattern["messages"][0]["content"]
        if "second_largest" in asked:
            return {"text": SECOND_LARGEST}
        if "fizzbuzz" in asked:
            return {"text": FIZZBUZZ}
        return {"text": IS_BALANCED if "is_balanced" in asked else TOP3}
    if kind == "tool_call":
        return {"text": "", "tool_calls": [{"type": "function", "function": {
            "name": want["name"], "arguments": json.dumps(want["arguments"])}}]}
    raise AssertionError(kind)


def weather(name: str = "get_weather", arguments: str = '{"city": "Lisbon"}') -> dict[str, Any]:
    return {"text": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arguments}}]}


def reply(answer: dict[str, Any], finish: str = "stop") -> dict[str, Any]:
    message = {"role": "assistant", "content": answer["text"], "tool_calls": answer.get("tool_calls") or [],
               **({"reasoning_content": answer["reasoning"]} if answer.get("reasoning") else {})}
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": {"completion_tokens": 3}}


class TheSet(unittest.TestCase):
    def test_ids_are_unique_and_every_kind_is_there(self):
        for name, set_ in SETS.items():
            ids = [p["id"] for p in set_["patterns"]]
            self.assertEqual(len(ids), len(set(ids)), name)
            self.assertEqual({p["kind"] for p in set_["patterns"]}, KINDS | ({CONFORMANCE} if name == "ds4" else set()),
                             name)

    def test_every_pattern_has_a_user_message_and_a_checker_the_runner_knows(self):
        for name, set_ in SETS.items():
            needle = [p for p in set_["patterns"] if p["kind"] == "needle"]
            for p in set_["patterns"]:
                # the last turn is the user's, or the result of a tool the model has to answer (a conformance case)
                self.assertIn(p["messages"][-1]["role"], ("user", "tool"), (name, p["id"]))
                self.assertIn(p["expect"]["type"], {"number", "json", "text", "contains", "python", "tool_call"},
                              (name, p["id"]))
                self.assertGreater(p.get("max_tokens", set_["request"]["max_tokens"]), 0, (name, p["id"]))
            self.assertEqual(set_["request"]["temperature"], 0, name)
            self.assertEqual(len(needle), 1, name)
            self.assertIn("{document}", needle[0]["messages"][0]["content"], name)
            self.assertGreaterEqual(needle[0]["needle"]["tokens"], 2000, name)

    def test_the_deepseek_sets_conformance_patterns_send_the_models_prompt_format(self):
        # the criterion asks for the model's prompt-format conformance cases end to end: what maya's offline
        # conformance suite proves of the server's rendering (serve/test_ds41_conformance.py), asked of the engine
        by_id = {p["id"]: p for p in SETS["ds4"]["patterns"]}
        self.assertEqual([p["id"] for p in SETS["ds4"]["patterns"] if p["kind"] == CONFORMANCE], CONFORMANCE_IDS)
        self.assertEqual(by_id["conformance-system-role"]["messages"][0]["role"], "system")
        self.assertEqual([m["role"] for m in by_id["conformance-earlier-turn"]["messages"]],
                         ["user", "assistant", "user"])
        tool = by_id["conformance-tool-result"]["messages"]
        self.assertEqual([m["role"] for m in tool], ["user", "assistant", "tool"])
        self.assertEqual(tool[2]["tool_call_id"], tool[1]["tool_calls"][0]["id"])
        self.assertEqual(by_id["conformance-thinking"]["chat_template_kwargs"], {"enable_thinking": True})
        self.assertTrue(by_id["conformance-thinking"]["expect"]["thinking"])
        for pid in CONFORMANCE_IDS[:-1]:
            self.assertNotIn("chat_template_kwargs", by_id[pid], pid)


class Numbers(unittest.TestCase):
    def test_a_number_is_read_with_either_separator(self):
        self.assertIn(decimal.Decimal(4042), kp.numbers_in("47 x 86 = 4042"))
        self.assertIn(decimal.Decimal("2.9"), kp.numbers_in("The change is 2.90 euros."))
        self.assertIn(decimal.Decimal("2.9"), kp.numbers_in("2,90"))
        self.assertIn(decimal.Decimal(4042), kp.numbers_in("4 042"))
        self.assertIn(decimal.Decimal(1234), kp.numbers_in("1,234 items"))
        self.assertIn(decimal.Decimal("1.234"), kp.numbers_in("1,234 items"))

    def test_nothing_is_read_from_words(self):
        self.assertEqual(kp.numbers_in("no digits here"), [])
        self.assertEqual(kp.numbers_in(""), [])


class Checkers(unittest.TestCase):
    def checked(self, expect: dict[str, Any], answer: dict[str, Any]) -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as d:
            return kp.check(expect, answer, pathlib.Path(d))

    def test_number(self):
        passed, detail = self.checked({"type": "number", "value": 4042}, {"text": "**4042**"})
        self.assertTrue(passed, detail)
        self.assertFalse(self.checked({"type": "number", "value": 4042}, {"text": "4041"})[0])
        self.assertTrue(self.checked({"type": "number", "value": 2.9}, {"text": "2,90"})[0])

    def test_json_is_strict_about_fences_and_exact(self):
        want = {"city": "Lisbon", "population": 505526, "coastal": True}
        expect = {"type": "json", "value": want}
        self.assertTrue(self.checked(expect, {"text": json.dumps(want)})[0])
        passed, detail = self.checked(expect, {"text": "```json\n" + json.dumps(want) + "\n```"})
        self.assertFalse(passed)
        self.assertIn("code fences", detail)
        self.assertFalse(self.checked(expect, {"text": json.dumps(dict(want, coastal=False))})[0])
        self.assertFalse(self.checked(expect, {"text": "Sure! Here it is."})[0])

    def test_text_tolerates_line_ends_and_blank_space_only(self):
        expect = {"type": "text", "value": "name,age,city\nAda,36,London"}
        self.assertTrue(self.checked(expect, {"text": "name,age,city\r\nAda,36,London\n"})[0])
        self.assertTrue(self.checked(expect, {"text": " name,age,city \n\nAda,36,London\n"})[0])
        self.assertFalse(self.checked(expect, {"text": "name,age,city\nAda,37,London"})[0])

    def test_contains(self):
        expect = {"type": "contains", "value": "amber falcon 6141"}
        self.assertTrue(self.checked(expect, {"text": "The secret phrase is 'amber falcon 6141'."})[0])
        passed, detail = self.checked(expect, {"text": "Amber Falcon 6141"})
        self.assertFalse(passed)
        self.assertIn("Amber Falcon 6141", detail)

    def test_code_runs_the_unit_test_on_the_answer(self):
        for pid, name, code in (("code-balanced-brackets", "is_balanced", IS_BALANCED),
                                ("code-top3-words", "top3", TOP3)):
            pattern = BY_ID[pid]
            passed, detail = self.checked(pattern["expect"], {"text": code})
            self.assertTrue(passed, detail)
            self.assertFalse(self.checked(pattern["expect"], {"text": f"def {name}(s):\n    return True\n"})[0],
                             pid)
            self.assertTrue(self.checked(pattern["expect"], {"text": f"```python\n{code}```"})[0], pid)

    def test_a_unit_test_that_does_not_end_is_a_failure(self):
        def never(cmd: list[str], **what: Any) -> None:
            raise subprocess.TimeoutExpired(cmd, what.get("timeout") or 0.0)
        run, kp.subprocess.run = kp.subprocess.run, never
        try:
            passed, detail = self.checked({"type": "python", "test": "x = 1\n"}, {"text": "x = 1"})
        finally:
            kp.subprocess.run = run
        self.assertFalse(passed)
        self.assertIn("did not end", detail)

    def test_tool_call(self):
        expect = BY_ID["tool-call-weather"]["expect"]
        self.assertTrue(self.checked(expect, weather())[0])
        self.assertTrue(self.checked(expect, weather(arguments='{"city": "Lisbon, Portugal"}'))[0])
        self.assertFalse(self.checked(expect, weather(name="get_time"))[0])
        self.assertFalse(self.checked(expect, weather(arguments='{"city": "Porto"}'))[0])
        self.assertFalse(self.checked(expect, weather(arguments="not json"))[0])
        self.assertFalse(self.checked(expect, {"text": "It is sunny."})[0])

    def test_the_number_checker_can_demand_the_thought_with_the_answer(self):
        expect = {"type": "number", "value": 2812, "thinking": True}
        passed, detail = self.checked(expect, {"text": "2812", "reasoning": "38 times 74 is 2812."})
        self.assertTrue(passed, detail)
        passed, detail = self.checked(expect, {"text": "2812"})
        self.assertFalse(passed)
        self.assertIn("no reasoning", detail)
        self.assertFalse(self.checked(expect, {"text": "2811", "reasoning": "a thought"})[0])
        # without the demand nothing is looked at beside the number: the answer of any other number pattern
        self.assertTrue(self.checked({"type": "number", "value": 2812}, {"text": "2812"})[0])

    def test_a_checker_nobody_wrote_is_refused(self):
        with self.assertRaises(KeyError):
            self.checked({"type": "vibes"}, {"text": "good"})


class NeedleAndRequest(unittest.TestCase):
    def test_the_document_is_the_same_every_time_and_reaches_its_tokens(self):
        first, count = kp.needle_document("amber falcon 6141", 2000, words)
        again = kp.needle_document("amber falcon 6141", 2000, words)
        self.assertEqual((first, count), again)
        self.assertTrue(2000 <= count < 2200, count)
        self.assertEqual(first.count("amber falcon 6141"), 1)
        self.assertTrue(0.4 * len(first) < first.index("amber falcon 6141") < 0.6 * len(first))
        self.assertNotIn("amber falcon 6141", kp.needle_document("blue heron 42", 50, words)[0])
        self.assertGreaterEqual(kp.needle_document("blue heron 42", 50, words)[1], 50)

    def test_the_request_is_greedy_without_thinking_and_carries_the_pattern(self):
        pattern = BY_ID["mul-47-86"]
        body, tokens = kp.request_for(pattern, SET["request"], words)
        self.assertEqual(body["messages"], pattern["messages"])
        self.assertEqual((body["max_tokens"], body["temperature"], body["stream"]), (400, 0, False))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("tools", body)
        self.assertEqual(tokens, len(words(pattern["messages"][0]["content"])))
        self.assertEqual(kp.request_for(pattern, SET["request"])[1], 0)

    def test_a_tool_pattern_carries_its_tools_and_a_cap_of_its_own(self):
        body, _ = kp.request_for(BY_ID["tool-call-weather"], SET["request"], words)
        self.assertEqual(body["tools"], BY_ID["tool-call-weather"]["tools"])
        self.assertEqual(body["max_tokens"], 200)

    def test_a_pattern_may_ask_for_thinking(self):
        asked = dict(BY_ID["mul-47-86"], chat_template_kwargs={"enable_thinking": True})
        self.assertEqual(kp.request_for(asked, SET["request"], words)[0]["chat_template_kwargs"],
                         {"enable_thinking": True})
        self.assertEqual(kp.request_for(BY_ID["mul-47-86"], SET["request"])[0]["chat_template_kwargs"],
                         {"enable_thinking": False})

    def test_the_needle_pattern_gets_its_document(self):
        pattern = BY_ID["needle-2k"]
        body, tokens = kp.request_for(pattern, SET["request"], words)
        text = body["messages"][0]["content"]
        self.assertNotIn("{document}", text)
        self.assertIn("the secret phrase is 'amber falcon 6141'", text)
        self.assertGreaterEqual(tokens, 2000)
        self.assertEqual(pattern["messages"][0]["content"].count("{document}"), 1)
        with self.assertRaises(AssertionError):
            kp.request_for(pattern, SET["request"], None)


class VerdictAndRun(unittest.TestCase):
    GOOD = {"pass": True}
    BAD = {"pass": False}

    def test_a_pattern_lost_from_the_reference_fails_the_verdict(self):
        v = kp.verdict({"reference": {"a": self.GOOD, "b": self.GOOD}, "sycl": {"a": self.GOOD, "b": self.BAD}})
        self.assertEqual((v["pass"], v["lost"], v["port_fails"]), (False, ["b"], ["b"]))

    def test_what_the_reference_fails_itself_is_listed_and_costs_the_port_nothing(self):
        v = kp.verdict({"reference": {"a": self.BAD, "b": self.GOOD}, "sycl": {"a": self.BAD, "b": self.GOOD}})
        self.assertEqual((v["pass"], v["lost"], v["reference_fails"], v["port_passed"], v["port_total"]),
                         (True, [], ["a"], 1, 2))

    def test_without_the_port_there_is_no_verdict(self):
        self.assertFalse(kp.verdict({"reference": {"a": self.GOOD}})["pass"])

    def test_one_engine_against_a_stand_in_that_answers_right_and_one_that_does_not(self):
        def pattern_of(body: dict[str, Any]) -> dict[str, Any]:
            return next((p for p in SET["patterns"] if p["messages"] == body["messages"]), BY_ID["needle-2k"])

        refusing = lambda body: reply({"text": "I cannot help with that.", "tool_calls": []}, "length")
        said: list[str] = []
        with tempfile.TemporaryDirectory() as d:
            right = kp.run_engine("sycl", pathlib.Path(d), SET["patterns"], SET["request"], pathlib.Path(d),
                                  lambda body: reply(right_answer(pattern_of(body))), words, said.append)
            wrong = kp.run_engine("sycl", pathlib.Path(d), SET["patterns"], SET["request"], pathlib.Path(d), refusing,
                                  words, said.append)
        self.assertEqual(sorted(right), sorted(BY_ID))
        self.assertEqual([pid for pid, r in right.items() if not r["pass"]], [])
        self.assertEqual(sorted(pid for pid, r in wrong.items() if r["pass"]), [])
        self.assertEqual({r["finish_reason"] for r in wrong.values()}, {"length"})
        self.assertEqual(right["tool-call-weather"]["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertGreaterEqual(right["needle-2k"]["prompt_tokens"], 2000)
        self.assertEqual(len(said), 2 * len(BY_ID))

    def test_the_deepseek_set_runs_through_the_runner_against_a_stand_in(self):
        set_ = SETS["ds4"]
        needle = next(p for p in set_["patterns"] if p["kind"] == "needle")
        by_messages = {json.dumps(p["messages"], sort_keys=True): p for p in set_["patterns"]}

        def pattern_of(body: dict[str, Any]) -> dict[str, Any]:
            return by_messages.get(json.dumps(body["messages"], sort_keys=True), needle)

        with tempfile.TemporaryDirectory() as d:
            right = kp.run_engine("sycl", pathlib.Path(d), set_["patterns"], set_["request"], pathlib.Path(d),
                                  lambda body: reply(right_answer(pattern_of(body))), words, lambda _: None)
        self.assertEqual([pid for pid, r in right.items() if not r["pass"]], [])
        self.assertGreater(right["conformance-thinking"]["reasoning_chars"], 0)
        self.assertEqual(right["conformance-system-role"]["reasoning_chars"], 0)


class CommandLine(unittest.TestCase):
    def test_the_documented_command_starts(self):
        """`python3 sycl/tests/known_patterns.py --help` names the options. Started as a script, Python puts the script's
        own folder on the import path, not the worktree's root: the harness puts it there for the siblings it imports."""
        done = subprocess.run([sys.executable, str(HERE / "known_patterns.py"), "--help"],
                              capture_output=True, text=True)
        self.assertEqual((done.returncode, "--pack" in done.stdout), (0, True), done.stderr)


if __name__ == "__main__":
    unittest.main()
