#!/usr/bin/env python3
"""sycl/tests/glm_agreement.py's parts that need no engine: a logits file, the metrics of one position, one prompt's
whole run and tail run, the verdict, the generated tokens' lines, the environment each engine runs in, and a run that
is ended by the engine's stall line or by its time limit (the engines here are small scripts).

    python3 -m unittest sycl.tests.glm_agreement_test
"""
import array
import contextlib
import io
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
        self.assertEqual(ga.verdict({"p": got}, {})["prompts"], {"p": False})

    def test_the_tail_does_not_decide(self):
        with scratch() as d:
            got = self.compared(d, (rows(self.A, self.A, self.A), rows(self.A, self.A)),
                                (rows(self.A, self.A, self.A), rows(self.B, self.A)))
        self.assertEqual((got["top1_agree"], got["tail"]["top1_agree"]), (1.0, 0.0))
        self.assertEqual(ga.verdict({"p": got}, {})["prompts"], {"p": True})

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


if __name__ == "__main__":
    unittest.main()
