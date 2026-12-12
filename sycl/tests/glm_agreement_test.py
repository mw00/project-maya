#!/usr/bin/env python3
"""sycl/tests/glm_agreement.py's parts that need no engine: a logits file, the metrics of one position, one prompt's
whole run and tail run, the verdict, the generated tokens' lines, the environment each engine runs in, and a run that
is ended by the engine's stall line or by its time limit (the engines here are small scripts).

    python3 -m unittest sycl.tests.glm_agreement_test
"""
import array
import contextlib
import io
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Callable, Iterator
from unittest.mock import patch

from sycl.tests import glm_agreement as ga

HEAP_ALIGN_TEST = pathlib.Path(ga.__file__).with_name("hip_heap_align_test.c")
HEAP_ALIGN_CPP_TEST = pathlib.Path(ga.__file__).with_name("hip_heap_align_cpp_test.cpp")


def within(top1=1.0, dlogprob=0.0, n=100):
    return {"positions": n, "top1_agree": top1, "mean_abs_dlogprob": dlogprob}


@contextlib.contextmanager
def scratch() -> Iterator[pathlib.Path]:
    """A directory that is gone when the test ends."""
    with tempfile.TemporaryDirectory() as d:
        yield pathlib.Path(d)


def rows(*each: list[float]) -> bytes:
    """The bytes of a MAYA_GLM_KL_DUMP file: `each` row, every one as long as the first."""
    return b"".join(array.array("f", row).tobytes() for row in each)


class OneFile(unittest.TestCase):
    def test_a_file_of_n_rows_gives_its_vocabulary_and_its_rows(self):
        with scratch() as d:
            (d / "whole.bin").write_bytes(rows([0.0, 1.0, 2.0], [3.0, 4.0, 5.0]))
            vocab, got = ga.read_rows(d / "whole.bin", 2)
        self.assertEqual((vocab, [list(r) for r in got]), (3, [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]))

    def test_a_size_that_is_not_whole_rows_is_refused(self):
        with scratch() as d, self.assertRaises(ValueError):
            (d / "ragged.bin").write_bytes(rows([0.0, 0.0, 0.0, 0.0]))
            ga.read_rows(d / "ragged.bin", 3)

    def test_a_file_that_is_not_there_raises_its_own_error(self):
        with scratch() as d, self.assertRaises(FileNotFoundError):
            ga.read_rows(d / "missing.bin", 3)


class OnePosition(unittest.TestCase):
    def test_the_same_logits_agree_on_every_measure(self):
        row = array.array("f", [1.0, 2.0, 3.0, 0.5])
        r = ga.compare_row(row, row, 2)
        self.assertEqual((r["same"], r["mean_abs"], r["argmax_abs"], r["kl"]), (True, 0.0, 0.0, 0.0))
        nll = -math.log(math.exp(3.0) / sum(math.exp(x) for x in row))
        self.assertAlmostEqual(r["nll_port"], nll)
        self.assertEqual(r["nll_port"], r["nll_ref"])

    def test_exchanged_leaders_are_a_disagreement(self):
        port = array.array("f", [3.0, 2.0, 1.0])
        ref = array.array("f", [2.0, 3.0, 1.0])
        r = ga.compare_row(port, ref, 2)
        self.assertFalse(r["same"])
        self.assertEqual((r["nll_port"] > 0.0, r["nll_ref"] > 0.0), (True, True))
        self.assertGreater(r["argmax_abs"], 0.0)
        self.assertGreater(r["kl"], 0.0)
        self.assertAlmostEqual(r["mean_abs"], ga.compare_row(ref, port, 2)["mean_abs"])


class OnePrompt(unittest.TestCase):
    """A prompt of 10 tokens of a vocabulary of 3 with a whole run of 3 rows and a tail run of 2 rows. Row i of a run
    of c rows predicts token 10 - c + i + 1, and its last row's token is not in the file: the whole run compares
    tokens 8 and 9, the tail run token 9."""
    TOKENS = [0, 1, 2, 0, 2, 1, 0, 1, 2, 1]
    A = [1.0, 2.0, 3.0]
    B = [3.0, 2.0, 1.0]

    def files(self, d: pathlib.Path, build: str, whole: bytes, tail: bytes) -> None:
        (d / f"{build}-p.whole.bin").write_bytes(whole)
        (d / f"{build}-p.decode.bin").write_bytes(tail)

    def compared(self, d: pathlib.Path, port: tuple[bytes, bytes], reference: tuple[bytes, bytes],
                 whole: int = 3) -> dict[str, Any]:
        self.files(d, "port", *port)
        self.files(d, "reference", *reference)
        return ga.compared(d, "p", self.TOKENS, whole, 2)

    def test_the_measures_are_the_whole_run_s_and_the_tail_s_stand_beside_them(self):
        same = (rows(self.A, self.A, self.A), rows(self.A, self.A))
        with scratch() as d:
            got = self.compared(d, same, same)
        self.assertEqual((got["positions"], got["top1_agree"], got["mean_abs_dlogprob"], got["tokens"]), (2, 1.0, 0.0, 10))
        self.assertEqual((got["tail"]["positions"], got["tail"]["top1_agree"], got["tail"]["mean_abs_dlogprob"]),
                         (1, 1.0, 0.0))

    def test_a_position_only_the_port_gets_wrong_counts_in_the_whole_run(self):
        with scratch() as d:
            got = self.compared(d, (rows(self.A, self.B, self.A), rows(self.A, self.A)),
                                (rows(self.A, self.A, self.A), rows(self.A, self.A)))
        self.assertAlmostEqual(got["top1_agree"], 0.5)
        self.assertGreater(got["mean_abs_dlogprob"], 0.0)
        self.assertEqual(ga.verdict({"p": got}, {})["within_thresholds"], {"p": False})

    def test_the_tail_does_not_decide(self):
        with scratch() as d:
            got = self.compared(d, (rows(self.A, self.A, self.A), rows(self.A, self.A)),
                                (rows(self.A, self.A, self.A), rows(self.B, self.A)))
        self.assertEqual((got["top1_agree"], got["tail"]["top1_agree"]), (1.0, 0.0))
        self.assertEqual(ga.verdict({"p": got}, {})["within_thresholds"], {"p": True})

    def test_a_whole_run_asked_longer_than_the_file_stops_at_its_last_known_token(self):
        same = (rows(*[self.A] * 9), rows(self.A, self.A))
        with scratch() as d:
            got = self.compared(d, same, same, whole=600)
        self.assertEqual((got["positions"], got["tail"]["positions"]), (8, 1))

    def test_builds_that_do_not_agree_on_the_vocabulary_are_refused(self):
        two = [1.0, 2.0]
        with scratch() as d, self.assertRaises(ValueError):
            self.compared(d, (rows(self.A, self.A, self.A), rows(self.A, self.A)),
                          (rows(two, two, two), rows(two, two)))

    def test_nothing_to_compare_is_refused(self):
        with scratch() as d, self.assertRaises(ValueError):
            ga.compared(d, "p", self.TOKENS, 0, 2)

    def test_no_tail_run_leaves_the_tail_empty(self):
        with scratch() as d:
            self.files(d, "port", rows(self.A, self.A, self.A), b"")
            self.files(d, "reference", rows(self.A, self.A, self.A), b"")
            got = ga.compared(d, "p", self.TOKENS, 3, 0)
        self.assertEqual((got["positions"], got["top1_agree"], got["tail"]), (2, 1.0, None))


class Verdict(unittest.TestCase):
    SAME = {"port": [1, 2], "reference": [1, 2]}
    OTHER = {"port": [1, 2], "reference": [1, 3]}

    def test_every_prompt_within_the_thresholds_and_three_continuations_pass(self):
        prompts = {n: within() for n in "abcd"}
        self.assertTrue(ga.verdict(prompts, {n: self.SAME for n in "abcd"})["pass"])
        self.assertTrue(ga.verdict(prompts, {"a": self.OTHER, "b": self.SAME, "c": self.SAME, "d": self.SAME})["pass"])

    def test_a_prompt_outside_either_threshold_fails(self):
        same = {n: self.SAME for n in "abcd"}
        self.assertFalse(ga.verdict({**{n: within() for n in "abc"}, "d": within(0.994)}, same)["pass"])
        self.assertFalse(ga.verdict({**{n: within() for n in "abc"}, "d": within(1.0, 0.0101)}, same)["pass"])
        self.assertTrue(ga.verdict({**{n: within() for n in "abc"}, "d": within(0.995, 0.01)}, same)["pass"])

    def test_two_continuations_that_differ_fail(self):
        prompts = {n: within() for n in "abcd"}
        cont = {"a": self.OTHER, "b": self.OTHER, "c": self.SAME, "d": self.SAME}
        self.assertFalse(ga.verdict(prompts, cont)["pass"])


class Generated(unittest.TestCase):
    def test_the_token_lines_and_nothing_else(self):
        self.assertEqual(ga.generated_ids("INFO context=4\nT 5\nT 7\nlogits dumped x\n"), [5, 7])
        self.assertEqual(ga.generated_ids(""), [])


def script(dir: pathlib.Path, body: str) -> pathlib.Path:
    """A stand-in for the engine in dir: a Python script that runs `body`, made executable."""
    path = dir / "maya"
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)
    return path


class Environments(unittest.TestCase):
    def test_both_engines_get_the_same_lane_and_each_its_own_card(self):
        envs = ga.engine_environments(pathlib.Path("/b/maya"), pathlib.Path("/h/maya"), 1, "0")
        self.assertEqual(envs["port"], (pathlib.Path("/b/maya"),
                                         {"ONEAPI_DEVICE_SELECTOR": "level_zero:1", "SYCL_CACHE_PERSISTENT": "0",
                                          "MAYA_GLM_CPU_LANE": "0"}))
        self.assertEqual(envs["reference"], (pathlib.Path("/h/maya"), {"HIP_VISIBLE_DEVICES": "0", "MAYA_GLM_CPU_LANE": "0"}))

    def test_a_lane_left_to_maya_is_not_in_either_environment(self):
        envs = ga.engine_environments(pathlib.Path("/b/maya"), pathlib.Path("/h/maya"), 0, "auto")
        self.assertEqual(envs["port"][1], {"ONEAPI_DEVICE_SELECTOR": "level_zero:0", "SYCL_CACHE_PERSISTENT": "0"})
        self.assertEqual(envs["reference"][1], {"HIP_VISIBLE_DEVICES": "0"})

    def test_a_reference_that_is_the_port_runs_where_the_port_runs(self):
        envs = ga.engine_environments(pathlib.Path("/b/maya"), pathlib.Path("/b/./maya"), 1, "14")
        self.assertEqual(envs["reference"], envs["port"])

    def test_a_port_on_two_cards_sees_both_and_splits_the_layers_and_the_reference_stays_on_its_card(self):
        envs = ga.engine_environments(pathlib.Path("/b/maya"), pathlib.Path("/b/maya"), 1, "0", port_gpus=[0, 1])
        self.assertEqual(envs["port"], (pathlib.Path("/b/maya"),
                                          {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1", "SYCL_CACHE_PERSISTENT": "0",
                                           "MAYA_GLM_CPU_LANE": "0"}))
        self.assertEqual(envs["reference"], (pathlib.Path("/b/maya"),
                                              {"ONEAPI_DEVICE_SELECTOR": "level_zero:1", "SYCL_CACHE_PERSISTENT": "0",
                                               "MAYA_GLM_CPU_LANE": "0"}))
        # the engine names no cards: it stopped at --gpus with "unknown argument" (2026-12-02, the first two-card run)
        self.assertEqual(ga.split_args([0, 1]), ["--layer-split", "auto"])
        self.assertEqual(ga.split_args(None), [])

    def test_port_cards_that_are_not_two_distinct_numbers_around_the_reference_s_are_refused(self):
        for asked, why in (("0", "two cards or more"), ("1,1", "each once"), ("0,2", "the reference's card"),
                           ("1,x", "card numbers")):
            r = subprocess.run([sys.executable, str(ga.__file__), "--pack", "/p", "--port", "/b/maya",
                                "--reference", "/b/maya", "--out", "/o", "--device", "1", "--port-gpus", asked],
                               capture_output=True, text=True)
            self.assertEqual((r.returncode, why in r.stderr), (2, True), asked)

    def test_the_reference_gets_the_heap_align_and_the_port_none(self):
        envs = ga.engine_environments(pathlib.Path("/b/maya"), pathlib.Path("/h/maya"), 0, "0",
                                       pathlib.Path("/o/hip_heap_align.so"))
        self.assertNotIn("LD_PRELOAD", envs["port"][1])
        self.assertEqual(envs["reference"][1]["LD_PRELOAD"], "/o/hip_heap_align.so")

    def test_a_preload_of_the_shell_stays_behind_the_heap_align(self):
        with patch.dict(ga.os.environ, {"LD_PRELOAD": "/x/first.so"}):
            envs = ga.engine_environments(pathlib.Path("/b/maya"), pathlib.Path("/h/maya"), 0, "0",
                                           pathlib.Path("/o/hip_heap_align.so"))
        self.assertEqual(envs["reference"][1]["LD_PRELOAD"], "/o/hip_heap_align.so /x/first.so")

    def test_no_preload_for_a_reference_that_is_the_port_or_without_the_heap_align(self):
        for reference, library in ((pathlib.Path("/b/maya"), pathlib.Path("/o/hip_heap_align.so")),
                                   (pathlib.Path("/h/maya"), None)):
            envs = ga.engine_environments(pathlib.Path("/b/maya"), reference, 0, "0", library)
            self.assertNotIn("LD_PRELOAD", envs["reference"][1], reference)

    @unittest.skipIf(not any(shutil.which(name) for name in ("cc", "gcc", "clang")), "no C compiler on this machine")
    def test_the_heap_align_is_built_from_its_source_and_passes_its_own_test(self):
        compiler = next(name for name in ("cc", "gcc", "clang") if shutil.which(name))
        with scratch() as d:
            library = ga.build_heap_align(d)
            self.assertIsNotNone(library)
            subprocess.run([compiler, "-O2", "-Wall", "-o", str(d / "hip_heap_align_test"), str(HEAP_ALIGN_TEST)],
                           check=True)
            tested = subprocess.run([str(d / "hip_heap_align_test")], env=dict(os.environ, LD_PRELOAD=str(library)),
                                    capture_output=True, text=True)
            loaded = subprocess.run([sys.executable, "-c", "pass"], env=dict(os.environ, LD_PRELOAD=str(library)))
        self.assertEqual((tested.returncode, tested.stdout.strip()), (0, "hip heap align: ok"), tested.stderr)
        self.assertEqual(loaded.returncode, 0)

    @unittest.skipIf(not any(shutil.which(name) for name in ("c++", "g++", "clang++")), "no C++ compiler on this machine")
    def test_the_cpp_routes_run_under_the_heap_align(self):
        compiler = next(name for name in ("c++", "g++", "clang++") if shutil.which(name))
        with scratch() as d:
            library = ga.build_heap_align(d)
            self.assertIsNotNone(library)
            subprocess.run([compiler, "-O2", "-pthread", "-o", str(d / "heap_align_cpp_test"), str(HEAP_ALIGN_CPP_TEST)],
                           check=True)
            tested = subprocess.run([str(d / "heap_align_cpp_test")], env=dict(os.environ, LD_PRELOAD=str(library)),
                                    capture_output=True, text=True)
        self.assertEqual((tested.returncode, tested.stdout.split(":")[0]), (0, "c++ under the aligning allocator"),
                         tested.stderr)

    def test_a_source_that_does_not_build_gives_no_library_and_the_complaint(self):
        with scratch() as d, patch.object(ga, "HIP_HEAP_ALIGN", d / "broken.c") as source, contextlib.redirect_stderr(
                io.StringIO()) as complaint:
            source.write_text("int f(void) { return this is not C; }\n")
            library = ga.build_heap_align(d)
        self.assertIsNone(library)
        self.assertRegex(complaint.getvalue(), "error")


class OneRun(unittest.TestCase):
    def test_an_engine_that_answers_gives_its_exit_code_its_output_and_its_command_line(self):
        with scratch() as d:
            log = d / "run.log"
            rc, out, _, cmd = ga.run_engine(script(d, 'print("T 5\\nT 7")\n'), d, 512, {"A": "b"}, ["--max-new", "2"], log)
            self.assertEqual(log.read_bytes(), b"")
        self.assertEqual((rc, ga.generated_ids(out)), (0, [5, 7]))
        self.assertEqual(cmd, [str(d / "maya"), "--glm-pack", str(d), "--max-context", "512", *ga.ENGINE_ARGS, "--max-new", "2"])

    def test_the_prompt_setting_is_the_engine_s_own_option_for_both_builds(self):
        self.assertEqual(ga.engine_args("auto"), ga.ENGINE_ARGS)
        self.assertEqual(ga.engine_args("0"), ("--expert-cache", "auto", "--prefill", "0", "--kv-streaming", "off",
                                               "--kv", "int8", "--greedy"))
        self.assertEqual(ga.engine_args("256"), ("--expert-cache", "auto", "--prefill", "256", "--kv-streaming", "off",
                                                "--kv", "int8", "--greedy"))
        with scratch() as d:
            rc, _, _, cmd = ga.run_engine(script(d, 'print("T 5\\nT 7")\n'), d, 512, {}, ["--max-new", "2"],
                                          d / "run.log", prefill="0")
        self.assertEqual((rc, cmd[7:9]), (0, ["--prefill", "0"]))

    def test_the_reference_gets_its_own_prompt_setting_only_when_one_is_given(self):
        self.assertEqual(ga.prefill_of("port", "auto", "0"), "auto")
        self.assertEqual(ga.prefill_of("reference", "auto", "0"), "0")
        self.assertEqual(ga.prefill_of("reference", "auto", None), "auto")

    def test_an_engine_on_its_stall_line_is_ended_at_once(self):
        body = ('import time\n'
                'import sys\n'
                'sys.stderr.write("glm fast: token 0 waiting > 10 s - CUDA0 last route seq 2, last answer 0\\n")\n'
                'sys.stderr.flush()\n'
                'time.sleep(60)\n')
        with scratch() as d:
            log = d / "run.log"
            rc, _, seconds, _ = ga.run_engine(script(d, body), d, 512, {}, [], log, 50)
            self.assertIn("token 0 waiting > 10 s", log.read_text())
        self.assertEqual(rc, ga.STALL_EXIT)
        self.assertLess(seconds, 20)

    def test_an_engine_past_its_time_limit_is_ended(self):
        with scratch() as d:
            rc, _, seconds, _ = ga.run_engine(script(d, "import time\ntime.sleep(60)\n"), d, 512, {}, [], d / "run.log", 3)
        self.assertEqual(rc, ga.STALL_EXIT + 1)
        self.assertLess(seconds, 20)

    def test_the_failure_names_the_stall_line_when_there_is_one(self):
        with scratch() as d:
            log = d / "run.log"
            log.write_text("INFO context=512\nglm fast: token 3 waiting > 70 s - CUDA0 last route seq 2\n")
            said = ga.failure("port", "passage", log, ["maya", "--glm-pack"])
            log.write_text("INFO context=512\nmaya: the pack is not there\n")
            unsaid = ga.failure("port", "passage", log, ["maya", "--glm-pack"])
        self.assertEqual(said, "glm agreement: port passage: the engine stalled: token 3 waiting > 70 s")
        self.assertEqual(unsaid, "glm agreement: port passage: the run failed: maya --glm-pack")


def one_run(codes: list[int], calls: list[str]) -> Callable[..., tuple[int, str, float, list[str]]]:
    """A stand-in for one run: it answers the next of `codes`, writes the engine's stall line for a stall, and notes
    the log it was given in `calls`."""
    def run(exe: pathlib.Path, pack: pathlib.Path, max_context: int, env_extra: dict[str, str], args: list[str],
            log: pathlib.Path, seconds: int) -> tuple[int, str, float, list[str]]:
        calls.append(log.name)
        rc = codes[min(len(calls) - 1, len(codes) - 1)]
        log.write_text("glm fast: token 4 waiting > 10 s - CUDA0 last route seq 2, last answer 0\n"
                       if rc == ga.STALL_EXIT else "INFO done\n")
        return rc, "T 5\n", 10.0, ["maya"]
    return run


class Restarts(unittest.TestCase):
    def restart(self, codes: list[int], restarts: int, ready: bool = True) -> tuple[Any, list[str], pathlib.Path]:
        calls: list[str] = []
        with scratch() as d:
            result = ga.run_engine_restarting(restarts, lambda: ready, d / "maya", d, 512, {}, [], d / "run.log", 50,
                                               one_run(codes, calls))
            made = result[4]
            self.assertEqual(sorted(p.name for p in d.iterdir() if p.name != "maya"),
                             sorted((["run.log"] if len(calls) == made + 1 else [])
                                    + [f"run.log.stalled-{i + 1}" for i in range(made)]))
            return result, calls, d

    def test_a_stalled_run_is_made_again_once_the_card_is_ready_and_its_log_is_kept(self):
        (rc, out, seconds, _, made), calls, _ = self.restart([ga.STALL_EXIT, ga.STALL_EXIT, 0], 2)
        self.assertEqual((rc, out, seconds, made), (0, "T 5\n", 30.0, 2))
        self.assertEqual(calls, ["run.log"] * 3)

    def test_without_a_restart_to_spare_the_stall_is_the_result(self):
        (rc, _, _, _, made), calls, _ = self.restart([ga.STALL_EXIT, 0], 0)
        self.assertEqual((rc, made, calls), (ga.STALL_EXIT, 0, ["run.log"]))
        (rc, _, _, _, made), calls, _ = self.restart([ga.STALL_EXIT, ga.STALL_EXIT, 0], 1)
        self.assertEqual((rc, made, calls), (ga.STALL_EXIT, 1, ["run.log"] * 2))

    def test_a_run_that_did_not_stall_is_not_made_again(self):
        (rc, _, seconds, _, made), calls, _ = self.restart([3], 2)
        self.assertEqual((rc, seconds, made, calls), (3, 10.0, 0, ["run.log"]))

    def test_a_restart_waits_for_the_card_to_have_its_memory_back(self):
        (rc, _, _, _, made), calls, _ = self.restart([ga.STALL_EXIT, 0], 2, ready=False)
        self.assertEqual((rc, made, calls), (ga.STALL_EXIT + 2, 1, ["run.log"]))

    def test_a_kept_log_holds_the_stall_line_of_its_run(self):
        with scratch() as d:
            log = d / "run.log"
            codes = [ga.STALL_EXIT, 0]
            rc, _, _, _, made = ga.run_engine_restarting(1, lambda: True, d / "maya", d, 512, {}, [], log, 50,
                                                          one_run(codes, []))
            self.assertEqual((rc, made), (0, 1))
            self.assertIn("token 4 waiting > 10 s", (d / "run.log.stalled-1").read_text())
            self.assertEqual(log.read_text(), "INFO done\n")

    def test_the_engine_itself_is_run_again_after_its_stall_line(self):
        with scratch() as d:
            marker = repr(str(d / "stalled.once"))
            body = ("import os, sys, time\n"
                    f"if os.path.exists({marker}):\n"
                    "    print('T 5')\n"
                    "else:\n"
                    f"    open({marker}, 'w').close()\n"
                    "    sys.stderr.write('glm fast: token 0 waiting > 10 s - CUDA0 last route seq 2, last answer 0\\n')\n"
                    "    sys.stderr.flush()\n"
                    "    time.sleep(60)\n")
            rc, out, _, _, made = ga.run_engine_restarting(1, lambda: True, script(d, body), d, 512, {}, [],
                                                           d / "run.log", 50)
            self.assertEqual((rc, out, made), (0, "T 5\n", 1))
            self.assertIn("token 0 waiting > 10 s", (d / "run.log.stalled-1").read_text())


class CardMemory(unittest.TestCase):
    def test_the_card_s_free_memory_is_the_probe_s_figure_for_that_card(self):
        with scratch() as d:
            probe = script(d, "print('gpu devices: 1')\nprint(\"[0] lz=1 platform='x' name='y' driver='z' "
                           "mem=23.91GiB free=22.49GiB max_alloc=22.7GiB pci=0000:03:00.0\")\n")
            self.assertEqual(ga.free_gib(probe, 0), 22.49)
            probe = script(d, "print('[1] lz=1 free=1.0GiB')\n")
            self.assertEqual(ga.free_gib(probe, 0), -1.0)

    def test_the_card_is_ready_within_128_mib_and_not_past_its_wait(self):
        with scratch() as d:
            probe = script(d, "print('[0] lz=1 free=22.30GiB pci=x')\n")
            self.assertTrue(ga.card_ready(probe, 0, 22.40))
            self.assertFalse(ga.card_ready(probe, 0, 22.50, seconds=0))

    def test_restarts_need_the_probe(self):
        with patch("sys.stderr"):
            self.assertEqual(ga.main(["--pack", "/p", "--port", "/x", "--reference", "/y", "--out", "/o",
                                      "--restarts", "1"]), 2)


class LossDifference(unittest.TestCase):
    @staticmethod
    def position(port: float, ref: float) -> dict[str, Any]:
        return {"same": True, "mean_abs": 0.0, "argmax_abs": 0.0, "kl": 0.0, "nll_port": port, "nll_ref": ref}

    def test_the_loss_difference_comes_with_its_paired_standard_error(self):
        got = ga.summarize([self.position(1.0, 0.5), self.position(2.0, 1.5), self.position(3.0, 4.0)])
        self.assertEqual((got["nll_diff"], got["nll_diff_se"]), (0.0, 0.5))

    def test_one_position_leaves_the_standard_error_open(self):
        got = ga.summarize([self.position(2.0, 1.0)])
        self.assertEqual((got["nll_diff"], got["nll_diff_se"]), (1.0, math.inf))


class FloorMeasures(unittest.TestCase):
    def test_a_distance_within_the_two_own_distances_passes(self):
        got = ga.floor_measures([0.5, 0.5], [0.3, 0.3], [0.2, 0.2])
        self.assertEqual((got["between"], got["port_own"], got["reference_own"], got["excess"], got["within"]),
                         (0.5, 0.3, 0.2, 0.0, True))

    def test_a_build_further_from_the_other_than_either_from_itself_fails(self):
        got = ga.floor_measures([0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.125, 0.125, 0.125])
        self.assertEqual((got["excess"], got["excess_se"], got["within"]), (0.125, 0.0, False))

    def test_an_excess_within_two_paired_standard_errors_passes(self):
        got = ga.floor_measures([0.75, 0.5], [0.5, 0.5], [0.0, 0.0])
        self.assertEqual((got["excess"], got["excess_se"], got["within"]), (0.125, 0.125, True))


class FloorOfOnePrompt(unittest.TestCase):
    """Six tokens of a vocabulary of 3 and dumps of 3 rows: the two positions whose next token is in the file."""
    TOKENS = [0, 1, 2, 0, 2, 1]
    A = [1.0, 2.0, 3.0]
    B = [3.0, 2.0, 1.0]
    C = [1.0, 3.0, 2.0]

    def floored(self, d: pathlib.Path, port: bytes, reference: bytes, port_lane: bytes,
                reference_lane: bytes) -> dict[str, Any]:
        for build, whole, lane in (("port", port, port_lane), ("reference", reference, reference_lane)):
            (d / f"{build}-p.whole.bin").write_bytes(whole)
            (d / f"{build}-p.lane.bin").write_bytes(lane)
        return ga.floored(d, "p", self.TOKENS, 3)

    def test_two_builds_that_differ_no_more_than_each_does_from_itself_pass(self):
        with scratch() as d:
            got = self.floored(d, rows(self.A, self.A, self.A), rows(self.A, self.A, self.A),
                              rows(self.B, self.B, self.B), rows(self.C, self.C, self.C))
        self.assertEqual((got["positions"], got["within"]), (2, True))
        self.assertEqual(got["measures"]["kl"]["between"], 0.0)
        self.assertGreater(got["measures"]["kl"]["port_own"], 0.0)
        self.assertGreater(got["measures"]["other_argmax"]["port_own"], 0.0)

    def test_a_port_further_from_the_reference_than_from_itself_fails(self):
        with scratch() as d:
            got = self.floored(d, rows(self.B, self.B, self.B), rows(self.A, self.A, self.A),
                              rows(self.B, self.B, self.B), rows(self.C, self.C, self.C))
        self.assertEqual((got["within"], got["measures"]["kl"]["port_own"]), (False, 0.0))
        self.assertGreater(got["measures"]["kl"]["excess"], 0.0)

    def test_dumps_that_do_not_all_have_one_vocabulary_are_refused(self):
        two = [1.0, 2.0]
        with scratch() as d, self.assertRaises(ValueError):
            self.floored(d, rows(self.A, self.A, self.A), rows(self.A, self.A, self.A), rows(two, two, two),
                         rows(self.C, self.C, self.C))


class ExpertCheck(unittest.TestCase):
    LINE = ("glm fast: CPU lane check (layer 3, types 19/22): relative L2 error vs the double reference: device "
            "0.01998, CPU lane 0.02678; device vs CPU lane 0.03151\n")

    def test_the_check_s_line_gives_its_layer_its_types_and_its_three_errors(self):
        with scratch() as d:
            (d / "lane.log").write_text("INFO context=4096\n" + self.LINE)
            got = ga.expert_check(d / "lane.log")
        self.assertEqual(got, {"layer": 3, "types": "19/22", "device": 0.01998, "cpu_lane": 0.02678,
                               "device_vs_cpu_lane": 0.03151})

    def test_a_log_without_the_line_gives_none(self):
        with scratch() as d:
            (d / "lane.log").write_text("INFO context=4096\n")
            self.assertIsNone(ga.expert_check(d / "lane.log"))
            self.assertIsNone(ga.expert_check(d / "none.log"))


def seam_files(d: pathlib.Path, mixer: list[float]) -> None:
    """maya's seam dump of the first forward in `d`: every seam of layers 0 and 1 is [1, 2, 2], but mixer-1."""
    for layer in ga.SEAM_LAYERS:
        for seam in ga.SEAM_NAMES:
            values = mixer if (seam, layer) == ("mixer", 1) else [1.0, 2.0, 2.0]
            (d / f"{seam}-{layer}.f32").write_bytes(array.array("f", values).tobytes())


class Seams(unittest.TestCase):
    def test_equal_seams_give_no_difference_and_one_that_parts_gives_its_relative_length(self):
        with scratch() as d:
            port, reference = d / "port", d / "reference"
            port.mkdir()
            reference.mkdir()
            seam_files(port, [1.0, 2.0, 2.0])
            seam_files(reference, [1.0, 2.0, 3.0])
            got = ga.seam_differences(port, reference)
        self.assertEqual(len(got), len(ga.SEAM_LAYERS) * len(ga.SEAM_NAMES))
        self.assertEqual(got["ffn_out-0"], 0.0)
        self.assertAlmostEqual(got["mixer-1"], 1.0 / math.sqrt(14.0))

    def test_a_zero_reference_is_no_difference_only_for_a_zero_port(self):
        with scratch() as d:
            for name, mixer in (("port", [0.0, 0.0, 0.0]), ("reference", [0.0, 0.0, 0.0]),
                                ("other", [1.0, 0.0, 0.0])):
                (d / name).mkdir()
                seam_files(d / name, mixer)
            zero = ga.seam_differences(d / "port", d / "reference")
            parting = ga.seam_differences(d / "other", d / "reference")
        self.assertEqual((zero["mixer-1"], parting["mixer-1"]), (0.0, math.inf))

    def test_a_seam_one_build_left_out_or_wrote_shorter_is_refused(self):
        with scratch() as d:
            for name in ("port", "reference"):
                (d / name).mkdir()
                seam_files(d / name, [1.0, 2.0, 2.0])
            (d / "reference" / "mixer-1.f32").unlink()
            with self.assertRaises(FileNotFoundError):
                ga.seam_differences(d / "port", d / "reference")
            seam_files(d / "reference", [1.0, 2.0, 2.0])
            (d / "port" / "mixer-1.f32").write_bytes(array.array("f", [1.0, 2.0]).tobytes())
            with self.assertRaises(ValueError):
                ga.seam_differences(d / "port", d / "reference")


class FloorVerdict(unittest.TestCase):
    CHECK = {"port": {"layer": 3, "types": "19/22", "device": 0.01998, "cpu_lane": 0.02678,
                      "device_vs_cpu_lane": 0.03151},
             "reference": {"layer": 3, "types": "19/22", "device": 0.01966, "cpu_lane": 0.027,
                           "device_vs_cpu_lane": 0.03176}}
    SEAMS = {"ffn_out-0": 7.6e-08, "mixer-1": 0.0}

    @staticmethod
    def prompt(within: bool = True, loss: float = 0.04, se: float = 0.03) -> dict[str, Any]:
        return {"floor": {"within": within}, "nll_diff": loss, "nll_diff_se": se}

    def test_within_the_floor_the_loss_the_check_and_the_seams_pass(self):
        prompts = {"passage": self.prompt(), "code": self.prompt(loss=-0.05)}
        got = ga.floor_verdict(prompts, self.CHECK, self.SEAMS)
        self.assertEqual((got["floor"], got["expert_check_within"], got["seams_within"], got["pass"]),
                         ({"passage": True, "code": True}, True, True, True))

    def test_each_part_fails_on_its_own(self):
        good = {"passage": self.prompt()}
        self.assertFalse(ga.floor_verdict({"passage": self.prompt(within=False)}, self.CHECK, self.SEAMS)["pass"])
        self.assertFalse(ga.floor_verdict({"passage": self.prompt(loss=0.07)}, self.CHECK, self.SEAMS)["pass"])
        above = {"port": dict(self.CHECK["port"], device=0.0217), "reference": self.CHECK["reference"]}
        self.assertFalse(ga.floor_verdict(good, above, self.SEAMS)["pass"])
        without = {"port": None, "reference": self.CHECK["reference"]}
        self.assertFalse(ga.floor_verdict(good, without, self.SEAMS)["pass"])
        self.assertFalse(ga.floor_verdict(good, self.CHECK, {**self.SEAMS, "mixer-1": 2e-06})["pass"])
        self.assertFalse(ga.floor_verdict({}, self.CHECK, self.SEAMS)["pass"])


FAKE_ENGINE = '''import array, os, sys
lane = os.environ.get("MAYA_GLM_CPU_LANE_CHECK") == "1"
row = @LANE@ if lane else @WHOLE@
dump = os.environ.get("MAYA_GLM_KL_DUMP")
if dump:
    path, n = dump.rsplit(",", 1)
    open(path, "wb").write(array.array("f", row).tobytes() * int(n))
else:
    print("T 5")
    print("T 6")
d = os.environ.get("GLM_CB_DIR")
if d:
    for layer in (0, 1):
        for seam in ("attn_norm", "mixer", "hc_attn_post", "ffn_norm", "ffn_out"):
            open(f"{d}/{seam}-{layer}.f32", "wb").write(array.array("f", [1.0, 2.0, @SEAM@]).tobytes())
sys.stderr.write("glm fast: CPU lane check (layer 3, types 19/22): relative L2 error vs the double reference: "
                 "device @DEVICE@, CPU lane 0.02678; device vs CPU lane 0.03151\\n")
'''


def fake_engine(dir: pathlib.Path, whole: list[float], lane: list[float], seam: float, device: str) -> pathlib.Path:
    """A stand-in for one build in dir: it writes what MAYA_GLM_KL_DUMP names (its rows `whole`, or `lane` when maya's
    expert check is switched on) and what GLM_CB_DIR names (every seam [1, 2, `seam`]), prints two tokens when it is
    asked for neither, and prints maya's expert check line with `device`."""
    dir.mkdir()
    body = FAKE_ENGINE
    for mark, value in (("@WHOLE@", whole), ("@LANE@", lane), ("@SEAM@", seam), ("@DEVICE@", device)):
        body = body.replace(mark, value if isinstance(value, str) else repr(value))
    path = dir / "maya"
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)
    return path


class FloorRun(unittest.TestCase):
    """main() with --floor on two stand-in engines: with the processor lane on each build's rows change, as on a real
    card; the rows with it off are what the two builds' distance is made of."""
    A = [1.0, 2.0, 3.0]
    B = [3.0, 2.0, 1.0]
    C = [1.0, 3.0, 2.0]

    def main(self, d: pathlib.Path, port: list[float], port_lane: list[float], port_seam: float
             ) -> tuple[int, dict[str, Any], str]:
        exe = {"port": fake_engine(d / "port", port, port_lane, port_seam, "0.01998"),
               "reference": fake_engine(d / "reference", self.A, self.C, 2.0, "0.01966")}
        said = io.StringIO()
        tokens = [i % 3 for i in range(600)]
        with patch.object(ga, "tokenizer_and_template", return_value=(None, None)), \
                patch.object(ga, "encode_prompt", return_value=tokens), contextlib.redirect_stdout(said):
            rc = ga.main(["--pack", str(d), "--port", str(exe["port"]), "--reference", str(exe["reference"]),
                          "--out", str(d / "out"), "--floor", "--whole-positions", "3", "--decode-positions", "0",
                          "--no-heap-align"])
        return rc, json.loads((d / "out" / "compare.json").read_text()), said.getvalue()

    def test_a_port_as_far_from_the_reference_as_from_itself_passes(self):
        with scratch() as d:
            rc, report, said = self.main(d, self.A, self.B, 2.0)
        self.assertEqual(rc, 0)
        self.assertEqual((report["pass"], report["expert_check_within"], report["seams_within"]), (True, True, True))
        self.assertEqual(report["floor"], {name: True for name in ("passage", "dialogue", "code", "german")})
        self.assertEqual(report["expert_check"]["port"]["device"], 0.01998)
        self.assertIn("glm agreement: PASS (the floor,", said)

    def test_a_port_further_from_the_reference_than_from_itself_fails(self):
        with scratch() as d:
            rc, report, _ = self.main(d, self.B, self.B, 2.0)
        self.assertEqual((rc, report["pass"], report["floor"]["passage"]), (1, False, False))
        self.assertEqual(report["prompts"]["passage"]["floor"]["measures"]["kl"]["port_own"], 0.0)

    def test_a_seam_that_parts_fails_the_run(self):
        with scratch() as d:
            rc, report, _ = self.main(d, self.A, self.B, 2.5)
        self.assertEqual((rc, report["seams_within"], report["pass"]), (1, False, False))

    def test_the_floor_needs_the_lane_off(self):
        with patch("sys.stderr"):
            self.assertEqual(ga.main(["--pack", "/p", "--port", "/x", "--reference", "/y", "--out", "/o",
                                      "--floor", "--cpu-lane", "14"]), 2)


if __name__ == "__main__":
    unittest.main()
