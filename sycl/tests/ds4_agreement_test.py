"""sycl/tests/ds4_agreement.py's verdict: the rule of its criterion on every prompt and over all of them together.

    python3 -m unittest sycl.tests.ds4_agreement_test
"""
import pathlib
import unittest
from unittest import mock

from sycl.tests import ds4_agreement as da


def rows(same: float, mean_abs: float = 0.001, positions: int = 800) -> list[dict]:
    alike = round(same * positions)
    return [{"same": i < alike, "mean_abs": mean_abs} for i in range(positions)]


class Verdict(unittest.TestCase):
    def test_every_prompt_within_both_bounds_passes(self):
        v = da.verdict({"passage": rows(0.997, 0.004), "dialogue": rows(1.0, 0.0), "code": rows(da.TOP1_MIN, da.DLOGPROB_MAX)})
        self.assertTrue(v["pass"])
        self.assertEqual([name for name, p in v["prompts"].items() if p["pass"]], ["passage", "dialogue", "code"])
        self.assertEqual((v["overall"]["positions"], v["top1_min"], v["dlogprob_max"]), (2400, da.TOP1_MIN, da.DLOGPROB_MAX))
        self.assertTrue(v["overall"]["pass"])

    def test_one_prompt_under_the_top_one_bound_fails_though_the_whole_is_above_it(self):
        # the whole's figure is an average: four prompts cannot carry a fifth past the bound
        v = da.verdict({"a": rows(1.0), "b": rows(1.0), "c": rows(1.0), "d": rows(1.0), "e": rows(0.985)})
        self.assertFalse(v["pass"])
        self.assertFalse(v["prompts"]["e"]["pass"])
        self.assertEqual([name for name, p in v["prompts"].items() if not p["pass"]], ["e"])
        self.assertGreaterEqual(v["overall"]["top1_agree"], da.TOP1_MIN)
        self.assertTrue(v["overall"]["pass"])

    def test_one_prompt_over_the_logprob_bound_fails(self):
        v = da.verdict({"a": rows(1.0, 0.001), "b": rows(1.0, da.DLOGPROB_MAX * 2)})
        self.assertFalse(v["pass"])
        self.assertEqual(v["prompts"]["b"]["mean_abs_dlogprob"], da.DLOGPROB_MAX * 2)

    def test_nothing_measured_is_no_pass(self):
        v = da.verdict({})
        self.assertFalse(v["pass"])
        self.assertEqual(v["overall"]["positions"], 0)
        self.assertFalse(da.figures([])["pass"])

    def test_the_measures_of_a_prompt_are_its_own(self):
        v = da.verdict({"a": rows(0.9, 0.02, 400), "b": rows(0.8, 0.01, 100)})
        self.assertEqual((v["prompts"]["a"]["positions"], round(v["prompts"]["a"]["top1_agree"], 3)), (400, 0.9))
        self.assertEqual((v["prompts"]["b"]["positions"], round(v["prompts"]["b"]["top1_agree"], 3)), (100, 0.8))
        self.assertEqual(v["overall"]["positions"], 500)
        self.assertEqual(round(v["overall"]["top1_agree"], 3), 0.88)


class ReferenceEnvironment(unittest.TestCase):
    """maya's HIP build runs with the heap alignment library loaded before it (first, with whatever LD_PRELOAD the
    environment holds after it): without it the engine dies at its first call into the runtime on this machine's C
    library. The port never gets it, nor a reference that is the port's own binary, nor the reference with
    --no-heap-align."""
    PORT = pathlib.Path("/w/build-sycl-aot/maya-ds4")
    HIP = pathlib.Path("/w/build-hip/maya-ds4")
    LIB = pathlib.Path("/w/out/hip_heap_align.so")

    def test_maya_hip_build_gets_the_library_first(self):
        env = da.engine_environment("reference", self.HIP, self.PORT, 0, self.LIB)
        self.assertEqual(env, {"HIP_VISIBLE_DEVICES": "0", "LD_PRELOAD": str(self.LIB)})

    def test_what_the_environment_already_loads_stays_after_it(self):
        with mock.patch.dict(da.os.environ, {"LD_PRELOAD": "/lib/other.so"}):
            env = da.engine_environment("reference", self.HIP, self.PORT, 0, self.LIB)
        self.assertEqual(env["LD_PRELOAD"], f"{self.LIB} /lib/other.so")

    def test_without_a_library_the_reference_runs_as_maya_starts_it(self):
        with mock.patch.dict(da.os.environ, {"LD_PRELOAD": "/lib/other.so"}):
            env = da.engine_environment("reference", self.HIP, self.PORT, 0, None)
        self.assertEqual(env, {"HIP_VISIBLE_DEVICES": "0"})

    def test_the_port_and_a_reference_that_is_the_port_get_no_library(self):
        with mock.patch.dict(da.os.environ, {"LD_PRELOAD": "/lib/other.so"}):
            self.assertEqual(da.engine_environment("port", self.PORT, self.PORT, 1, self.LIB),
                             {"ONEAPI_DEVICE_SELECTOR": "level_zero:1", "SYCL_CACHE_PERSISTENT": "0"})
            self.assertEqual(da.engine_environment("reference", pathlib.Path("/w/./build-sycl-aot/maya-ds4"), self.PORT, 0,
                                                  self.LIB),
                             {"ONEAPI_DEVICE_SELECTOR": "level_zero:0", "SYCL_CACHE_PERSISTENT": "0"})


if __name__ == "__main__":
    unittest.main()
