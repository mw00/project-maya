"""CPU-only checks for serving profiles and measurements."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "nemochonk"))
import kv_matrix as kv


def alloc(dev, ctx, mtp=0):
    return (f"nemochonk: KV_ALLOC dev={dev} rank=0 tp_n=1 trunk=4 mtp={mtp} ctx={ctx} resident={ctx} "
            f"ring=5120 idx_host=0 k=3 v=2 index=1 fp16=2 mtp_kv={mtp} gpu={6 + mtp} host=2")


class TestMatrix(unittest.TestCase):
    def test_profiles(self):
        for fit in (8, 16):
            for pt in (0, 1024):
                for k in range(2, 9):
                    for v in range(2, 9):
                        name = f"k{k}v{v}-p{pt}-i{fit}"
                        profile = kv.parse_profile(name)
                        self.assertEqual(profile, kv.Profile(k, v, pt, fit))
                        self.assertEqual(profile.name, name)
                        self.assertEqual(profile.flags(), ["--k", f"kvarn{k}", "--v", f"kvarn{v}",
                                                           "--kv-kvarn-iters", str(fit), "--kv-tail", str(pt)])
                        self.assertEqual(profile.identity, f"kvarn{k}/kvarn{v}-it{fit}-pt{pt}-d256-i4x128-g128")
        self.assertEqual(kv.Q8.flags(), ["--kv", "q8", "--kv-tail", "0"])
        self.assertEqual(kv.Q8.identity, "q8")
        control = kv.parse_profile("q8-p1024")
        self.assertEqual(control.flags(), ["--kv", "q8", "--kv-tail", "1024"])
        self.assertEqual(control.identity, "q8-pt1024-d256-i4x128-g128")
        for name in ("q8-p128", "q8-p1792", "k4v4-p128-i16", "k4v4-p1792-i16",
                     "k1v4-p0-i16", "k4v9-p0-i8", "k4v4-p1024-i12", "k4v4-p0-i16-extra"):
            with self.assertRaises(ValueError):
                kv.parse_profile(name)

    def test_protocol(self):
        line = "DONE 128 8192 750.6 330.2 length 18 19 0 89726 157530"
        d = kv.answer(line, 8192, 128)
        self.assertEqual((d["d_acc"], d["d_off"]), (18, 19))
        result = kv.rates([d, dict(d, prompt_ms=249.4, decode_ms=1669.8)])
        self.assertAlmostEqual(result["pp"], 16384)
        self.assertAlmostEqual(result["tg"], 128)
        for bad in ("DONE 128 8192 1 1 length", line.replace(" 0 ", " 1 "), line.replace("128", "127"),
                    line.replace("330.2", "nan"), line.replace("length", "stop"), line.replace(" 0 ", " bad ")):
            with self.assertRaises(ValueError):
                kv.answer(bad, 8192, 128)

    def test_measurement(self):
        lines = [alloc(0, 8192), alloc(1, 8192)]
        self.assertEqual(kv.allocation(lines * 2, 8192, False)["cache"], 16)
        for bad in (lines[:1], lines + [alloc(1, 4096)], [lines[0], lines[1].replace("gpu=6", "gpu=5")]):
            with self.assertRaises(ValueError):
                kv.allocation(bad, 8192, False)
        with self.assertRaises(ValueError):
            kv.allocation(lines, 8192, True)

    def test_serial_driver(self):
        child = """
print('READY 32768 stop pause', flush=True)
for n in (32, 128):
    assert input() == f'GEN {n} temperature=0 cold=1 1,2'
    print(f'DONE {n} 2 3 4 length 1 2 0', flush=True)
assert input() == 'QUIT'
"""
        with tempfile.TemporaryDirectory() as tmp, patch.object(kv, "sample", return_value=[65000, 23000, 24000]):
            row = kv.execute([sys.executable, "-B", "-c", child], Path(tmp), [([1, 2], 32), ([1, 2], 128)], 5)
            self.assertEqual([d["produced"] for d in row["answers"]], [32, 128])
            self.assertEqual(row["peak_delta_mib"], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
