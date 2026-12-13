"""serve/test_gpu_limits.py - the Settings > GPU limits' server half: what nvidia-smi's output says and what a set
does with it.  The commands are mocked: no GPU, no nvidia-smi, no card is touched."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import gpu_limits as G  # noqa: E402

ROWS = "0, NVIDIA GeForce RTX 5090, 600.00, 400.00, 600.00, 600.00"
TEMP_OK = ("    Temperature\n"
           "        GPU Current Temp                               : 42.17 C\n"
           "        GPU Target Temperature Specification           : 65 C\n"
           "    Supported GPU_TARGET_TEMP\n"
           "        Min                                            : 65 C\n"
           "        Max                                            : 91 C\n")
TEMP_NA = ("    Temperature\n"
           "        GPU Target Temperature Specification           : N/A\n"
           "    Supported GPU_TARGET_TEMP\n"
           "        Min                                            : N/A\n"
           "        Max                                            : N/A\n")


class GpuLimits(unittest.TestCase):
    def limits_run(self, rows=ROWS, temp=TEMP_OK):
        """A _run stand-in: it answers the queries and records the sets."""
        sets = []

        def run(args, timeout=G.SMI_TIMEOUT):
            a = " ".join(str(x) for x in args)
            if a.startswith("--query-gpu=index,name"):
                return rows, 0
            if a.startswith("--query-gpu=index,power"):
                return "0, 400.00, 600.00", 0
            if "SUPPORTED_GPU_TARGET_TEMP" in a:
                return temp, 0
            if " -pl " in f" {a} " or " -gtt " in f" {a} ":
                sets.append(a)
                return "", 0
            return "", 1

        return run, sets

    def test_limits_reads_the_cards_own_figures(self):
        run, sets = self.limits_run()
        with mock.patch.object(G, "_run", run):
            j = G.limits()
        self.assertTrue(j["nvidia"])
        g = j["gpus"][0]
        self.assertEqual((g["index"], g["name"]), (0, "NVIDIA GeForce RTX 5090"))
        self.assertEqual(g["power"], {"current_w": 600.0, "min_w": 400.0, "max_w": 600.0, "default_w": 600.0})
        self.assertEqual(g["temp"], {"min_c": 65.0, "max_c": 91.0, "current_c": 65.0})
        self.assertEqual(sets, [])

    def test_limits_without_nvidia_or_nvidia_sm_i(self):
        with mock.patch.object(G.shutil, "which", lambda name: None):
            self.assertEqual(G.limits(), {"gpus": [], "nvidia": False})
        run, _sets = self.limits_run(rows="")
        with mock.patch.object(G, "_run", run):
            self.assertEqual(G.limits(), {"gpus": [], "nvidia": False})

    def test_a_card_without_a_target_temperature_hides_the_slider(self):
        run, _sets = self.limits_run(temp=TEMP_NA)
        with mock.patch.object(G, "_run", run):
            self.assertIsNone(G.limits()["gpus"][0]["temp"])
            with self.assertRaises(ValueError):
                G.set_temp(0, 70)

    def test_set_power_validates_and_sets(self):
        run, sets = self.limits_run()
        with mock.patch.object(G, "_run", run):
            self.assertIsNone(G.set_power(0, 450))
            self.assertEqual(sets, ["-i 0 -pl 450"])
            with self.assertRaises(ValueError):
                G.set_power(0, 350)          # (below the driver's minimum)
            with self.assertRaises(ValueError):
                G.set_power(0, 700)          # (above the driver's maximum)
            self.assertEqual(len(sets), 1)

    def test_a_refused_set_says_why(self):
        def run(args, timeout=G.SMI_TIMEOUT):
            return "Insufficient Permissions", 1
        with mock.patch.object(G, "_run", run):
            err = G._set(0, "-pl", "450")
        self.assertIn("elevated", err)

    def test_a_set_the_driver_warns_about_is_an_error(self):
        # nvidia-smi -gtt exits 0 with "not supported ... treating as warning and moving on" on a card without the
        # feature (measured on an RTX 5090): the warning is the answer, not a success
        def run(args, timeout=G.SMI_TIMEOUT):
            a = " ".join(str(x) for x in args)
            if a.startswith("--query-gpu=index,power"):
                return "0, 400.00, 600.00", 0
            if "SUPPORTED_GPU_TARGET_TEMP" in a:
                return TEMP_OK, 0
            if " -gtt " in f" {a} ":
                return ("GPU Target Temperature Threshold not supported for GPU 00000000:01:00.0.\n"
                        "Treating as warning and moving on.\nAll done."), 0
            return "", 0
        with mock.patch.object(G, "_run", run):
            self.assertIn("does not support", G.set_temp(0, 70))

    def test_apply_sets_what_it_is_given_and_answers_fresh(self):
        run, sets = self.limits_run()
        with mock.patch.object(G, "_run", run):
            out = G.apply({"power_limit_w": 450, "temp_limit_c": 70})
            self.assertEqual(sets, ["-i 0 -pl 450", "-i 0 -gtt 70"])
            self.assertTrue(out["nvidia"])
            with self.assertRaises(ValueError):
                G.apply(None)
            with self.assertRaises(ValueError):
                G.apply({"index": 7, "power_limit_w": 450})
            with self.assertRaises(ValueError):
                G.apply({"power_limit_w": 1})


if __name__ == "__main__":
    unittest.main()