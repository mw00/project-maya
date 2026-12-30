"""Pascal (compute capability 6.x) in Maya's setup: accepted as experimental, built with CUDA 12 for its own arch like
Volta, and anything older still refused (#212, #214).  No GPU needed."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import maya


def gpu(index, arch, name, vram):
    return {"index": index, "arch": arch, "name": name, "vram_gb": vram, "driver": "580.126.20"}


class PascalSetupTests(unittest.TestCase):
    def setUp(self):
        self.a = SimpleNamespace(gpu=None, gpus=None)

    def test_a_p40_can_be_used(self):
        p40 = gpu(0, "61", "Tesla P40", 24)
        self.assertEqual(maya.choose_gpus(self.a, [p40]), [p40])
        self.a.gpu = 0
        self.assertEqual(maya.choose_gpus(self.a, [p40]), [p40])

    def test_older_than_pascal_is_refused(self):
        m40 = gpu(0, "52", "Tesla M40", 24)
        with self.assertRaises(SystemExit):
            maya.choose_gpus(self.a, [m40])
        self.a.gpu = 0
        with self.assertRaises(SystemExit):
            maya.choose_gpus(self.a, [m40])
        self.a.gpu = 1                                  # a P40 beside it is fine, the M40 is not offered
        p40 = gpu(1, "61", "Tesla P40", 24)
        self.assertEqual(maya.choose_gpus(self.a, [m40, p40]), [p40])

    def test_a_tiny_card_is_left_out_of_the_automatic_pick(self):
        v100s = [gpu(i, "70", "Tesla V100-PCIE-32GB", 32) for i in range(3)]
        p400 = gpu(3, "61", "Quadro P400", 2)
        a = SimpleNamespace(gpu=None, gpus=None, yes=True, check=False)
        self.assertEqual(maya.choose_gpus(a, v100s + [p400]), v100s)
        self.assertEqual(maya.choose_gpus(a, [v100s[0], p400]), [v100s[0]])
        a.gpus = "0,1,2,3"                               # asked for by name: still taken
        self.assertEqual(maya.choose_gpus(a, v100s + [p400]), v100s + [p400])
        mixed = [gpu(0, "86", "RTX 3090", 24), gpu(1, "86", "RTX 3060", 12)]
        a.gpus = None                                    # half the VRAM is not "tiny": both offered
        self.assertEqual(maya.choose_gpus(a, mixed), mixed)

    def test_pascal_builds_like_volta(self):
        self.assertEqual(maya.arch_setting([61]), "61")
        self.assertEqual(maya.nvcc_range([61]), ((12, 0), (13, 0)))
        self.assertEqual(maya.pick_nvcc([("/cuda13/nvcc", (13, 0)), ("/cuda12/nvcc", (12, 8))], [61]),
                         ("/cuda12/nvcc", (12, 8)))
        self.assertIn("Pascal", maya.toolkit_hint([61]))

    def test_qwen4_pascal_gate(self):
        p5200 = gpu(0, "61", "Quadro P5200", 16)
        v100 = gpu(0, "70", "Tesla V100-PCIE-32GB", 32)
        p400 = gpu(1, "61", "Quadro P400", 2)
        self.assertEqual(maya.qwen4_min_cc([p5200]), 60)
        self.assertEqual(maya.qwen4_min_cc([v100, p400]), 70)
        self.assertEqual(maya.choose_gpus(self.a, [p5200], min_cc=maya.qwen4_min_cc([p5200]), family="qwen4moe"), [p5200])
        self.assertEqual(maya.choose_gpus(self.a, [v100, p400], min_cc=maya.qwen4_min_cc([v100, p400]), family="qwen4moe"), [v100])

    def test_nemochonk_pascal_gate(self):
        p40 = gpu(0, "61", "Tesla P40", 24)
        v100 = gpu(0, "70", "Tesla V100-PCIE-32GB", 32)
        p400 = gpu(1, "61", "Quadro P400", 2)
        self.assertEqual(maya.nemochonk_min_cc([p40, gpu(1, "61", "Tesla P40", 24)]), 60)
        self.assertEqual(maya.nemochonk_min_cc([v100, p400]), 70)
        self.assertEqual(maya.choose_gpus(self.a, [p40], min_cc=maya.nemochonk_min_cc([p40]), family="nemochonk"), [p40])
        self.assertEqual(maya.choose_gpus(self.a, [v100, p400], min_cc=maya.nemochonk_min_cc([v100, p400]), family="nemochonk"), [v100])

    def test_ds4_gguf_pascal_gate(self):
        p40 = gpu(0, "61", "Tesla P40", 24)
        v100 = gpu(0, "70", "Tesla V100-PCIE-32GB", 32)
        p400 = gpu(1, "61", "Quadro P400", 2)
        p100 = gpu(0, "60", "Tesla P100-PCIE-16GB", 16)
        self.assertEqual(maya.ds4_gguf_min_cc([p40, gpu(1, "61", "Tesla P40", 24)]), 61)
        self.assertEqual(maya.ds4_gguf_min_cc([v100, p400]), 70)
        self.assertLess(int(p100["arch"]), maya.ds4_gguf_min_cc([p100]))   # (sm_60: no __dp4a for ds4_iq.cu)
        self.assertEqual(maya.choose_gpus(self.a, [p40], min_cc=maya.ds4_gguf_min_cc([p40]), family="deepseek"), [p40])
        self.assertEqual(maya.choose_gpus(self.a, [v100, p400], min_cc=maya.ds4_gguf_min_cc([v100, p400]), family="deepseek"), [v100])
        self.assertEqual(maya.DS4_MIN_CC, 70)   # (EXL3 stays Volta and newer)

    def test_volta_and_newer_unchanged(self):
        self.assertEqual(maya.arch_setting([70]), "70")   # (by name: never "native", which takes every card)
        self.assertEqual(maya.arch_setting([86, 89]), "86;89")
        self.assertEqual(maya.nvcc_range([86]), ((12, 0), None))
        self.assertLess(maya.MIN_CC, maya.VALIDATED_CC)
        self.assertEqual(maya.VALIDATED_CC, 70)


if __name__ == "__main__":
    unittest.main()
