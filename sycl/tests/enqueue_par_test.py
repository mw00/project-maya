"""sycl/tests/enqueue_par.py's parts that need no server: the two configurations it derives from the one given - the
setting in one and out of the other, nothing else different, the one given left as it is - and the ids it names when
the answers of two runs are compared.

    python3 -m unittest sycl.tests.enqueue_par_test
"""
import copy
import pathlib
import unittest

from sycl.tests import enqueue_par as ep

LOG = pathlib.Path("/not-written/enqueue-par.engine.log")
BASE = {"exe": "/build/maya", "port": 8097, "log": "/runs/engine.log", "args": ["--parallel", "2"],
        "env": {"MAYA_SYCL_MOE": "1", "MAYA_GLM_RESERVE_MB": "2048"}}


class TheTwoConfigurations(unittest.TestCase):
    def test_the_one_with_the_setting_carries_it_and_is_otherwise_the_configuration_given(self):
        cfg = ep.with_setting(BASE, "1", LOG)
        self.assertEqual(cfg["env"], {"MAYA_SYCL_MOE": "1", "MAYA_GLM_RESERVE_MB": "2048", ep.SETTING: "1"})
        self.assertEqual(cfg["log"], str(LOG))
        for key in ("exe", "port", "args"):
            self.assertEqual(cfg[key], BASE[key])

    def test_the_one_without_it_takes_it_out_of_a_configuration_that_has_it(self):
        given = copy.deepcopy(BASE)
        given["env"][ep.SETTING] = "1"
        cfg = ep.with_setting(given, None, LOG)
        self.assertNotIn(ep.SETTING, cfg["env"])
        self.assertEqual(cfg["env"], BASE["env"])
        self.assertEqual(given["env"][ep.SETTING], "1")

    def test_the_one_without_it_leaves_a_configuration_that_lacks_it_as_it_is(self):
        cfg = ep.with_setting(BASE, None, LOG)
        self.assertEqual(cfg["env"], BASE["env"])
        self.assertEqual(cfg["args"], BASE["args"])

    def test_a_configuration_without_an_environment_gets_one_for_the_setting(self):
        cfg = ep.with_setting({"exe": "/build/maya"}, "1", LOG)
        self.assertEqual(cfg["env"], {ep.SETTING: "1"})

    def test_the_configuration_given_is_not_written_to(self):
        before = copy.deepcopy(BASE)
        ep.with_setting(BASE, "1", LOG)
        ep.with_setting(BASE, None, LOG)
        self.assertEqual(BASE, before)


class TheNamedAnswers(unittest.TestCase):
    def test_the_same_texts_in_both_name_no_pattern(self):
        off = {"a": {"pass": True, "text": "42"}, "b": {"pass": False, "text": "I cannot"}}
        self.assertEqual(ep.differences(off, copy.deepcopy(off)), [])

    def test_a_differing_text_and_an_answer_one_run_lacks_are_named_in_order(self):
        off = {"b": {"pass": True, "text": "42"}, "a": {"pass": True, "text": "7"}, "c": {"pass": True, "text": "1"}}
        on = {"a": {"pass": True, "text": "7"}, "b": {"pass": False, "text": "43"}, "d": {"pass": True, "text": "9"}}
        self.assertEqual(ep.differences(off, on), ["b", "c", "d"])

    def test_an_earlier_answer_counts_as_differing(self):
        off = {"a": {"pass": True, "text": "42"}}
        self.assertEqual(ep.differences(off, {}), ["a"])


if __name__ == "__main__":
    unittest.main()
