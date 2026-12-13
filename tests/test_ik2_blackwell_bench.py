import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tools.ik2 import blackwell_bench as bench


def response(prompts=2041, cached=0, output=256, offered=0, accepted=0, text="1, 2, 3"):
    return {
        "usage": {"prompt_tokens": prompts, "completion_tokens": output, "prompt_tokens_details": {"cached_tokens": cached}},
        "timing": {
            "cache_n": cached, "prompt_n": prompts - cached, "predicted_n": output,
            "prompt_ms": 1000.0, "prompt_per_second": float(prompts - cached) if prompts > cached else None,
            "predicted_ms": 2000.0, "predicted_per_second": output / 2.0,
            "draft_n": offered, "draft_n_accepted": accepted,
        },
        "text": text, "client_ttft_ms": 1100.0, "client_visible_span_ms": 2100.0, "client_content_events": 30,
    }


class BlackwellBenchTest(unittest.TestCase):
    def test_workloads_are_repeatable_with_a_combined_deep_fixture(self):
        args = "acceptance", 2, "456789012345", "Inkling"
        a = tuple(bench.workloads(*args))
        b = tuple(bench.workloads(*args))
        self.assertEqual(a, b)
        self.assertEqual(sum(c.target == 131072 for _, c, _ in a), 2)
        self.assertEqual(sum(c.name == "decode-short" for _, c, _ in a), 2)
        self.assertEqual({body["max_tokens"] for _, c, body in a if c.name in {"context-128k", "decode-short"}}, {256})
        self.assertEqual(len({body["messages"][0]["content"] for _, c, body in a if c.cache == "cold"}),
                         sum(c.cache == "cold" for _, c, _ in a))
        prime, reuse = [body for rep, case, body in a if rep == 1 and case.cache in {"prime", "reuse"}]
        self.assertEqual(prime["messages"][0], reuse["messages"][0])
        self.assertEqual([entry["role"] for entry in reuse["messages"]], ["user", "assistant", "user"])

    def test_drafting_pair_sets_proven_plain_override(self):
        a = list(bench.workloads("drafting", 1, "123456789012", "Inkling"))
        self.assertEqual(len(a), 6)
        for (_, plain, first), (_, draft, second) in zip(a[::2], a[1::2]):
            self.assertFalse(plain.draft)
            self.assertTrue(draft.draft)
            self.assertEqual(plain.template, draft.template)
            self.assertEqual(first["strata_tune"], {"spec": 1})
            self.assertNotIn("strata_tune", second)

    def test_single_case_retains_required_prefix_prime(self):
        cases = list(bench.workloads("acceptance", 1, "456789012345", "Inkling", ("prefix-reuse",)))
        self.assertEqual([case.name for _, case, _ in cases], ["prefix-prime", "prefix-reuse"])
        self.assertEqual(cases[0][2]["messages"][0], cases[1][2]["messages"][0])

    def test_preflight_rejects_busy_and_wrong_context(self):
        maya = bench.Maya(bench.DEFAULT_URL, 10)
        for slot, message in (
            ({"n_ctx": bench.CONTEXT, "is_processing": True}, "serving a request"),
            ({"n_ctx": 8192, "is_processing": False}, "Expected 1048576 context tokens"),
        ):
            with self.subTest(slot=slot), patch.object(maya, "json", return_value=[slot]):
                with self.assertRaisesRegex(bench.BenchError, message):
                    maya.idle()
        with patch.object(maya, "json", return_value=[]):
            with self.assertRaisesRegex(bench.BenchError, "one request slot"):
                maya.idle()

    def test_tokenized_length_includes_inkling_text_prefill(self):
        maya = bench.Maya(bench.DEFAULT_URL, 10)
        reply = {"count": 46, "max_model_len": bench.CONTEXT}
        with patch.object(maya, "json", side_effect=[reply, {"count": 2}, reply]) as calls:
            self.assertEqual(maya.prompt_count({}), 48)
            self.assertEqual(maya.prompt_count({}), 48)
        calls.assert_any_call("/tokenize", {"content": "<|message_model|><|content_text|>"})

    def test_sse_uses_request_timing_and_client_first_content(self):
        s = response()
        data = (
            b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n',
            b": heartbeat\n",
            b'data: {"choices":[{"delta":{"content":"1"}}]}\n',
            b'data: {"choices":[{"delta":{"content":", 2"}}]}\n',
            b"data: " + json.dumps({"choices": [], "usage": s["usage"], "timings": s["timing"]}).encode() + b"\n",
            b"data: [DONE]\n",
        )
        maya = bench.Maya(bench.DEFAULT_URL, 30)
        with patch.object(maya, "idle"), patch.object(maya, "request", return_value=BytesIO(b"".join(data))), \
                patch.object(bench.time, "monotonic", side_effect=[0, 1, 2, 3, 4, 5, 6]):
            result = maya.complete({})
        self.assertEqual(result["text"], "1, 2")
        self.assertEqual(result["client_ttft_ms"], 3000)
        self.assertEqual(result["client_visible_span_ms"], 1000)
        self.assertEqual(result["timing"]["predicted_ms"], 2000)
        self.assertEqual(result["client_content_events"], 2)

    def test_stream_deadline_survives_heartbeat(self):
        maya = bench.Maya(bench.DEFAULT_URL, 3)
        with patch.object(maya, "idle"), patch.object(maya, "request", return_value=BytesIO(b": heartbeat\n")), \
                patch.object(bench.time, "monotonic", side_effect=[0, 4]):
            with self.assertRaisesRegex(bench.BenchError, "deadline"):
                maya.complete({})

    def test_plain_samples_require_measured_draft_counters_and_full_output(self):
        case = bench.Case("plain")
        for sample, message in (
            (response(offered=1), "despite the plain override"),
            (response(output=255), "instead of 256"),
            (response(cached=30), "cached tokens in a cold run"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(bench.BenchError, message):
                bench.measured(case, sample, 2041, None)
        no_counter = response()
        no_counter["timing"].pop("draft_n")
        with self.assertRaisesRegex(bench.BenchError, "valid draft counters"):
            bench.measured(case, no_counter, 2041, None)
        sample = bench.measured(case, response(), 2041, None)
        self.assertEqual(sample["output_tokens"], 256)
        self.assertEqual(sample["drafts_offered"], 0)

    def test_context_validation_checks_actual_prompt(self):
        case = bench.Case("long", target=131072)
        bench.validate_prompt(case, 130880)
        with self.assertRaisesRegex(bench.BenchError, "outside the range"):
            bench.validate_prompt(case, 105000)
        with self.assertRaisesRegex(bench.BenchError, "does not fit"):
            bench.validate_prompt(bench.Case("oversize"), bench.CONTEXT)

    def test_prefix_run_uses_actual_reply(self):
        prime = bench.Case("prefix-prime", output=12, cache="prime")
        reuse = bench.Case("prefix-reuse", output=12, cache="reuse")
        with TemporaryDirectory() as directory:
            args = argparse.Namespace(variant="baseline", suite="acceptance", repetitions=1, url=bench.DEFAULT_URL,
                                      timeout=10, out=Path(directory) / "samples.json")
            maya = Mock()
            maya.model.return_value = "Inkling"
            maya.prompt_count.side_effect = [2041, 2060]
            maya.complete.side_effect = [response(output=3, text=" Okay"), response(prompts=2060, cached=2041, output=3)]
            with patch.object(bench, "Maya", return_value=maya), patch.object(bench, "cases_for", return_value=(prime, reuse)), \
                    redirect_stdout(StringIO()):
                self.assertEqual(bench.run(args, "012345678901"), 0)
            self.assertEqual(maya.complete.call_args_list[1][0][0]["messages"][1]["content"], " Okay")
            report = json.loads(args.out.read_text())
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["summary"]["prefix-reuse"]["cached_tokens"]["median"], 2041)

    def test_failed_run_keeps_prior_sample(self):
        cases = (bench.Case("first"), bench.Case("second"))
        with TemporaryDirectory() as directory:
            args = argparse.Namespace(variant="baseline", suite="acceptance", repetitions=1, url=bench.DEFAULT_URL,
                                      timeout=10, out=Path(directory) / "samples.json")
            maya = Mock()
            maya.model.return_value = "Inkling"
            maya.prompt_count.return_value = 2041
            maya.complete.side_effect = [response(), bench.BenchError("Maya is serving a request")]
            with patch.object(bench, "Maya", return_value=maya), patch.object(bench, "cases_for", return_value=cases), \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(bench.run(args, "012345678901"), 1)
            report = json.loads(args.out.read_text())
            self.assertEqual(report["status"], "incomplete")
            self.assertIn("serving a request", report["error"])
            self.assertEqual(len(report["samples"]), 1)


if __name__ == "__main__":
    unittest.main()
