"""setup.py's Intel GPU detection: discrete Arc cards are taken, a processor's own GPU gets a plain message."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup as S  # noqa: E402


def card(root: Path, n: int, vendor: str, device: str, bar2_gib: float = 0.0):
    d = root / f"card{n}" / "device"
    d.mkdir(parents=True)
    (d / "vendor").write_text(vendor + "\n")
    (d / "device").write_text(device + "\n")
    size = int(bar2_gib * 2 ** 30)
    rows = ["0x0 0x0 0x0", "0x0 0x0 0x0", f"0x{0x4000000000:x} 0x{0x4000000000 + size - 1:x} 0x14220c" if size
            else "0x0 0x0 0x0"]
    (d / "resource").write_text("\n".join(rows) + "\n")


class IntelGpus(unittest.TestCase):
    def test_families(self):
        self.assertEqual(S.intel_family(0xE20B), "Battlemage")   # B580
        self.assertEqual(S.intel_family(0x56A0), "Alchemist")    # A770
        self.assertIsNone(S.intel_family(0x4680))                # UHD 770
        self.assertIsNone(S.intel_family(0x7D55))                # a Core Ultra's Arc Graphics

    def test_linux_discrete_card_beside_the_processors_gpu(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            card(root, 0, "0x8086", "0x4680")
            card(root, 1, "0x8086", "0xe20b", 12.0)
            card(root, 2, "0x10de", "0x1db6", 32.0)
            (root / "card1-DP-1").mkdir()
            gpus = S.intel_gpus(root)
        self.assertEqual([g["device"] for g in gpus], [0x4680, 0xE20B])
        ok, msg = S.intel_verdict(gpus)
        self.assertIsNone(msg)
        self.assertEqual(len(ok), 1)
        self.assertAlmostEqual(ok[0]["vram_gb"], 12.0)

    def test_integrated_only_is_told_so(self):
        with tempfile.TemporaryDirectory() as t:
            card(Path(t), 0, "0x8086", "0x4680")
            ok, msg = S.intel_verdict(S.intel_gpus(Path(t)))
        self.assertEqual(ok, [])
        self.assertIn("integrated GPU: not supported", msg)
        self.assertIn("discrete Arc", msg)

    def test_no_intel_gpu(self):
        with tempfile.TemporaryDirectory() as t:
            card(Path(t), 0, "0x10de", "0x1db6", 32.0)
            self.assertEqual(S.intel_verdict(S.intel_gpus(Path(t))), ([], "no Intel GPU found"))

    def test_windows_adapters(self):
        rows = [{"DriverDesc": "Intel(R) UHD Graphics 770", "MatchingDeviceId": "PCI\\VEN_8086&DEV_4680",
                 "DriverVersion": "32.0.101.6078", "HardwareInformation.qwMemorySize": 1073741824},
                {"DriverDesc": "Intel(R) Arc(TM) B580 Graphics", "MatchingDeviceId": "pci\\ven_8086&dev_e20b",
                 "DriverVersion": "32.0.101.8250", "HardwareInformation.qwMemorySize": 12 * 2 ** 30}]
        gpus = S.parse_intel_adapters(json.dumps(rows))
        self.assertEqual([g["discrete"] for g in gpus], [False, True])
        ok, msg = S.intel_verdict(gpus)
        self.assertIsNone(msg)
        self.assertEqual(ok[0]["name"], "Intel(R) Arc(TM) B580 Graphics")
        self.assertEqual(S.parse_intel_adapters(json.dumps(rows[0]))[0]["family"], None)   # (one adapter: an object)
        self.assertEqual(S.parse_intel_adapters(""), [])

    def test_a_small_card(self):
        g = S.parse_intel_adapters(json.dumps({"DriverDesc": "Intel(R) Arc(TM) A380 Graphics",
                                               "MatchingDeviceId": "PCI\\VEN_8086&DEV_56A5",
                                               "HardwareInformation.qwMemorySize": 6 * 2 ** 30}))
        ok, msg = S.intel_verdict(g)
        self.assertEqual(ok, [])
        self.assertIn("8 GB or more", msg)


ARC = {"index": 0, "name": "Intel(R) Arc(TM) B580 Graphics", "vram_gb": 12.0, "device": 0xE20B,
       "family": "Battlemage", "discrete": True, "driver": "32.0.101.9175", "vendor": "intel"}
UHD = {"index": 0, "name": "Intel(R) UHD Graphics 770", "vram_gb": 0.0, "device": 0x4680, "family": None,
       "discrete": False, "driver": "", "vendor": "intel"}


class Backend(unittest.TestCase):
    """maya.py's --backend intel: found by itself on a PC whose only usable GPU is a discrete Arc card, Inkling-2-Mini
    only, an integrated GPU refused in words; NVIDIA and AMD PCs keep their backend."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import maya
        cls.maya = maya

    def first(self, nvidia, amd, intel):
        from unittest.mock import patch
        m = self.maya
        with patch.object(m, "apple_silicon", return_value=False), patch.object(m.S, "gpus", return_value=nvidia), \
                patch.object(m.S, "amd_gpus", return_value=amd), patch.object(m.S, "intel_gpus", return_value=intel), \
                patch.object(m, "installed_hip_info", return_value=None):
            return m.first_run_backend()

    def test_first_run(self):
        self.assertEqual(self.first([], [], [ARC]), "intel")
        self.assertEqual(self.first([], [], [UHD]), "cuda")                       # (an iGPU alone: as before)
        self.assertEqual(self.first([], [], []), "cuda")
        self.assertEqual(self.first([{"index": 0, "arch": "86"}], [], [ARC]), "cuda")   # (NVIDIA first, as before)
        amd = [{"index": 0, "arch": self.maya.HIP_ARCHS[0], "name": "x", "vram_gb": 24.0}]
        self.assertEqual(self.first([], amd, [ARC]), "hip")                        # (a supported AMD card: as before)

    def test_build_folder(self):
        m = self.maya
        try:
            m.select_build_backend("intel")
            self.assertEqual(m.BUILD.name, "build-sycl")
            self.assertEqual(m.IK2_EXE.parent.name, "build-sycl")
        finally:
            m.select_build_backend("cuda")
        self.assertEqual(m.BUILD.name, "build")

    def test_other_models_refused(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        m = self.maya
        a = SimpleNamespace(backend="intel", gpu=None, gpus=None, model=m.MM3)   # (DeepSeek: on Intel since v1.2.17)
        with patch.object(m, "fail", side_effect=RuntimeError) as fail, patch.object(m, "step"):
            with self.assertRaises(RuntimeError):
                m.check_pc(a, "minimax")
        self.assertIn("Intel backend runs", fail.call_args.args[0])
        self.assertIn("only for now", fail.call_args.args[0])

    def test_integrated_refused(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        m = self.maya
        a = SimpleNamespace(backend="intel", gpu=None, gpus=None, model=m.IK2)
        with patch.object(m, "fail", side_effect=RuntimeError) as fail, patch.object(m, "step"), \
                patch.object(m, "say"), patch.object(m.S, "intel_gpus", return_value=[UHD]):
            with self.assertRaises(RuntimeError):
                m.check_pc(a, "ik2")
        self.assertIn("integrated GPU: not supported", fail.call_args.args[0])

    def test_two_gpus_refused(self):
        import ik2_fit as F
        self.assertIn("one GPU", F.unsupported("intel", True, 2, []))
        self.assertIsNone(F.unsupported("intel", True, 1, []))
        self.assertIsNone(F.unsupported("intel", False, 0, []))

    def test_oneapi_found(self):
        win = S.WIN
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "oneAPI"
            b = root / "compiler" / "latest" / "bin"
            b.mkdir(parents=True)
            (root / "compiler" / "latest" / "lib").mkdir()
            self.assertIsNone(S.find_oneapi([str(root)]))
            (root / ("setvars.bat" if win else "setvars.sh")).write_text("")
            (b / ("icx.exe" if win else "icpx")).write_text("")
            one = S.find_oneapi([str(root)])
            self.assertEqual(Path(one["compiler"]).name, "icx.exe" if win else "icpx")
            self.assertEqual(one["root"], str(root))
            self.assertTrue(one["lib_dirs"])
        self.assertIsNone(S.find_oneapi([str(Path(t) / "gone")]))

    def test_monitor_card(self):
        """The Monitor's reader: the discrete Intel adapter (not the processor's own), its memory from the counters."""
        from serve import telemetry as T

        class Pdh:
            def ok(self):
                return True

            def values(self):
                return {"engine": [("pid_1_luid_0x00000000_0x0000beef_phys_0_eng_0_engtype_3d", 37.0)],
                        "dedicated": [("luid_0x00000000_0x0000beef_phys_0", 5 << 30)], "shared": []}
        adapters = [("Intel(R) UHD Graphics 770", 0x8086, 128 << 20, 0, 0xAAAA),
                    ("Intel(R) Arc(TM) B580 Graphics", 0x8086, 12 << 30, 0, 0xBEEF),
                    ("NVIDIA GeForce", 0x10DE, 24 << 30, 0, 0xCCCC)]
        g = T._WinIntelGpu(0, adapters=adapters, pdh=Pdh())
        self.assertTrue(g.ok())
        self.assertEqual(g.name(), "Intel(R) Arc(TM) B580 Graphics")
        r = g.read()
        self.assertEqual((r["mem_total"], r["mem_used"], r["util"]), (12 << 30, 5 << 30, 37.0))
        self.assertFalse(T._WinIntelGpu(0, adapters=adapters[:1], pdh=Pdh()).ok())
        with tempfile.TemporaryDirectory() as t:
            card(Path(t), 0, "0x8086", "0x4680")
            card(Path(t), 1, "0x8086", "0xe20b", 12.0)
            d = T._IntelDrm(0, drm=t)
            self.assertTrue(d.ok())
            self.assertEqual(d.read()["mem_total"], 12 << 30)
            self.assertIn("Battlemage", d.name())


if __name__ == "__main__":
    unittest.main()
